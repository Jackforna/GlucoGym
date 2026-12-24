"""
Bolus advice for a meal, used by the monitor page.

The dose suggested on the page is the agent's, inside a safety envelope: the forecast of forecast.py
lowers it in half units until it no longer ends below 70 mg/dL, and the shield of env.py still
applies. The standard calculator stays, as the reference every clinician would use.

The three blocks:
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

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.calibration import cached, carb_ratio_for, settings_for
from glucogym.env import DT, Gluco_env, absorbed_fraction, insulin_on_board

# The package lives one folder below the repository root, where data/ and the agents are
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SETTINGS = os.path.join(ROOT, "data", "settings.json")
MODEL = os.path.join(ROOT, "ppo_tight2")  # the agent the page asks; see agent_backtest.py

# How many times the standard calculator's own answer the agent's plan may be before it is treated
# as nonsense rather than as a different opinion. The range check below it is not enough on its
# own: widening env.CR_range so that a fitted patient fits inside it makes `clamped` False, and
# the very plan the range check was there to stop becomes the suggestion again. This one does not
# depend on the range at all, so it keeps working whatever the agent was trained on.
SANE_PLAN_FACTOR = 2.0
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


def standard_calculator(meal, bg, iob, s, kind=None):
    # The ratio this meal is dosed with: its own once calibration.py says that one is ready,
    # the global one until then. Passing kind=None keeps the old behaviour for existing callers.
    cr = carb_ratio_for(kind, cached(), s["carb_ratio"]) if kind else s["carb_ratio"]
    meal_u = meal["carbs_g"] / cr
    correction = (bg - s["target"]) / s["isf"]
    raw = meal_u + correction - iob
    dose = max(0.0, np.floor(raw / DOSE_STEP) * DOSE_STEP)
    # Warsaw method: fat and protein give a delayed rise, usually covered 2-5 hours later
    fpu = (4 * meal["protein_g"] + 9 * meal["fat_g"]) / 100
    return {
        "meal_U": round(meal_u, 2), "correction_U": round(correction, 2), "iob_U": round(iob, 2),
        "dose_U": float(dose), "raw_U": round(raw, 2), "carb_ratio_used": round(cr, 1),
        "fpu": round(fpu, 1), "fpu_carb_equiv_g": round(fpu * 10, 0),
    }


def get_agent():
    global _agent
    if _agent is None:
        from glucogym.env import load_agent        # needs stable_baselines3: only loaded when used
        _agent = load_agent(MODEL, Gluco_env())
    return _agent


def build_env(meal, bg, trend, boluses, meals, now, s, minutes_to_meal=0):
    # Rebuild the environment state from the real data: the patient as the agent would see him now
    env = Gluco_env(randomize_patient=False)
    env.reset(seed=0)
    # The patient handed to the agent is CLAMPED to the range it was trained on, and the real
    # values are kept beside it. This is not cosmetic: asked to plan for a patient outside that
    # range the policy does not degrade gently, it breaks. With the fitted breakfast pair
    # (ISF 30.2, 8.0 g/U -> 3.77 mg/dL per gram against a trained maximum of 3.2) its plan went
    # from 5.0 U to 24.5 U and from 12 g of rescue sugar to 117 g -- a dose that would be
    # dangerous, paired with sugar to catch the fall it causes. Clamping moves the simulated
    # patient toward LESS carbohydrate sensitivity than the fit found, so the agent plans for a
    # smaller rise and errs downward, which is the safe direction. The calculator is untouched and
    # still uses the fitted pair; `clamped` says this happened so the page can refuse to present
    # the agent's number as a suggestion.
    env.ISF = min(max(s["isf"], env.ISF_range[0]), env.ISF_range[1])
    cr_factor = s["isf"] / s["carb_ratio"]              # mg/dL per gram, as in the simulator
    env.CR_factor = min(max(cr_factor, env.CR_range[0]), env.CR_range[1])
    env.clamped = (env.ISF != s["isf"]) or (env.CR_factor != cr_factor)
    env.asked_for = {"isf": s["isf"], "cr_mgdl_per_g": round(cr_factor, 2)}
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
    return env


def agent_advice(meal, bg, trend, boluses, meals, now, s, minutes_to_meal=0):
    # What the agent injects at this instant. It decides again every 20-40 minutes, so this is the
    # first instalment of a plan, not the whole meal bolus: agent_plan() rolls the rest forward.
    env = build_env(meal, bg, trend, boluses, meals, now, s, minutes_to_meal)
    obs = env.observe()
    action = get_agent().predict(obs, deterministic=True)[0]
    dose, sugar = float(action[0]) * env.dose_step, float(action[1]) * 15.0
    shielded, sugar_s, _ = env._shield(dose, sugar)
    # The agent only saw patients inside these ranges: outside them its dose is an extrapolation.
    # These are the ranges of env.py. An agent trained with train_mb.py --randomize saw a different
    # set, centred on the ISF and CR fitted to the real data, so for those agents this flag is only
    # a rough guide: the ranges actually used are the ones printed by the training run.
    trained = not getattr(env, "clamped", False)
    return {"dose_U": float(shielded), "requested_U": dose, "sugar_g": float(sugar_s),
            "shield_changed": bool(shielded != dose or sugar_s != sugar),
            "injections_left": int(env._injections_left()),
            "outside_training": not trained,
            "patient": {"isf": env.ISF, "cr_mgdl_per_g": round(env.CR_factor, 2),
                        "isf_range": env.ISF_range, "cr_range": env.CR_range,
                        "asked_for": getattr(env, "asked_for", None),
                        "clamped": bool(getattr(env, "clamped", False))}}


FPU_DELAY_MIN = 150.0       # env.theta_fpu: when the fat-protein rise is at its strongest


def _rollout(meal, bg, trend, boluses, meals, now, s, minutes_to_meal, hours):
    env = build_env(meal, bg, trend, boluses, meals, now, s, minutes_to_meal)
    env.episode_minutes = env.t + hours * 60
    agent = get_agent()
    schedule, sugar = [], 0.0
    obs = env.observe()
    for _ in range(int(hours * 60 / 10) + 5):          # a decision every 20-40 min: this is plenty
        minute = env.t
        action = agent.predict(obs, deterministic=True)[0]
        before_insulin, before_carbs = len(env.active_boluses), len(env.active_carbs)
        obs, _, terminated, truncated, _ = env.step(action)
        if len(env.active_boluses) > before_insulin:
            schedule.append({"in_min": int(round(minute)),
                             "dose_U": round(float(env.active_boluses[-1]["dose"]), 2)})
        for c in env.active_carbs[before_carbs:]:
            if c["theta"] == env.theta_rescue:          # only the rescue sugar, not the meal
                sugar += c["grams"]
        if terminated or truncated:
            break
    return schedule, sugar


def agent_plan(meal, bg, trend, boluses, meals, now, s, minutes_to_meal=0, hours=4.0, split_fpu=True):
    """The whole sequence of injections the agent would make over the next hours, not just the first.

    The agent of env.py does not give one bolus per meal: it decides again every 20-40 minutes and
    doses in instalments, watching the sensor. Comparing its first instalment with a pen bolus is
    comparing two different things, so here the environment is rolled forward and every injection is
    collected.

    The rollout runs inside the simulator, so the glucose it reacts to is simulated, not real: the
    plan is what the agent would do IF the patient behaved like env.py. It is a reasonable estimate
    of the total, not a prediction of the future.
    """
    schedule, sugar = _rollout(meal, bg, trend, boluses, meals, now, s, minutes_to_meal, hours)
    total = sum(x["dose_U"] for x in schedule)

    # The fat-protein share, moved to where it is actually needed.
    #
    # Rapid insulin is finished in four to five hours; the rise from fat and protein is at its
    # strongest around 150 minutes and goes on for six to eight. An agent that gives that share with
    # the meal lands the insulin while the carbohydrates are still coming in, which is a low first
    # and a high afterwards, with nothing left to cover it. How much of its dose IS that share is
    # measured, not assumed: the same rollout is run again on the same meal with the fat and the
    # protein set to zero, and the difference is what the agent was adding for them.
    later = 0.0
    if split_fpu and (float(meal.get("fat_g") or 0) > 0 or float(meal.get("protein_g") or 0) > 0):
        lean = {**meal, "protein_g": 0.0, "fat_g": 0.0}
        lean_schedule, _ = _rollout(lean, bg, trend, boluses, meals, now, s, minutes_to_meal, hours)
        lean_total = sum(x["dose_U"] for x in lean_schedule)
        measured = max(0.0, total - lean_total)
        # The agent doses in steps, so when it crosses one the whole jump would be charged to the
        # fat and protein. Cap it at what they can justify: their carbohydrate equivalent divided
        # by the carb ratio. Above that the difference is the agent's granularity, not physiology.
        fpu = (4 * float(meal.get("protein_g") or 0) + 9 * float(meal.get("fat_g") or 0)) / 100
        cap = fpu * Gluco_env().fpu_carb_equiv / float(s["carb_ratio"])
        later = round(min(measured, cap) / DOSE_STEP) * DOSE_STEP
        if later:
            # Take it off the instalments that are closest to the meal, latest first
            left = later
            for x in reversed(schedule):
                cut = min(x["dose_U"], left)
                x["dose_U"] = round(x["dose_U"] - cut, 2)
                left -= cut
                if left <= 1e-9:
                    break
            later -= left                       # if there was not enough to take off, move less
            schedule = [x for x in schedule if x["dose_U"] > 0]
            schedule.append({"in_min": int(FPU_DELAY_MIN), "dose_U": round(later, 2), "fpu": True})
    total_now = sum(x["dose_U"] for x in schedule if not x.get("fpu"))
    return {"total_U": round(float(total), 2), "with_meal_U": round(float(total_now), 2),
            "fpu_U": round(float(later), 2), "fpu_delay_min": int(FPU_DELAY_MIN),
            "sugar_g": round(float(sugar), 1), "schedule": schedule, "hours": hours,
            "now_U": float(schedule[0]["dose_U"]) if schedule and schedule[0]["in_min"] == 0 else 0.0,
            "simulated": True}


def calibration_note(kind, cal, cr_used):
    """What the page should tell the user about where this ratio came from, and what is still
    missing. None when there is no calibration on disk yet."""
    if not cal:
        return None
    group = (cal.get("groups") or {}).get(kind)
    note = {"meal": kind or None, "carb_ratio_used": round(cr_used, 1),
            "global_g_per_U": cal["global"]["g_per_U"],
            "ready": sorted((cal.get("ready") or {}).keys()),
            "waiting": {k: v.get("needs") for k, v in (cal.get("groups") or {}).items()
                        if v.get("status") == "waiting" and v.get("needs")}}
    if group:
        note["status"] = group.get("status")
        note["why"] = group.get("why")
    return note


def advice(meal, current, points, events, minutes_to_meal=0, exercise_soon=False):
    s = load_settings()
    if not all(k in s for k in ("carb_ratio", "isf", "target")):
        return {"error": "Set carb ratio, ISF and target first (Settings)."}
    # Which meal this is, before the dict is stripped to its numbers: it selects the ratio
    kind = str(meal.get("name") or "").strip().lower()
    meal = {k: max(0.0, float(meal.get(k) or 0)) for k in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}
    meal["sugars_g"] = min(meal["sugars_g"], meal["carbs_g"])
    if current is None:
        return {"error": "No glucose reading available."}

    now = datetime.now().astimezone()
    bg = float(current["mgdl"])
    age = minutes_ago(datetime.fromisoformat(current["t"]), now)
    # The same estimator the page's own forecast uses, and for the same reason: a two-point
    # difference against the oldest reading still inside a fixed window jumps whenever that reading
    # falls out of it, and the trend feeds both the calculator and the agent.
    import glucogym.forecast as _forecast
    trend = _forecast.recent_slope(points, now, minutes_ago, bg if age <= 5 else None)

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

    # One ratio for the whole answer. The calculator, the agent and the scenarios all read it
    # from `s`, so swapping it here is what keeps the three of them saying the same thing.
    cal = cached()
    # The fitted pair, not just the ratio: see settings_for. One swap, so the calculator, the agent
    # and the scenarios below all describe the same patient.
    s_day = dict(s)                     # the whole-day patient, before the meal's own pair
    s = settings_for(kind, cal, s)
    cr_used = s["carb_ratio"]
    # The agent is NOT handed the meal's pair as if it were the patient. A meal ratio belongs to the
    # meal, not to the person: handing the breakfast pair (8.0 g/U) to the simulator describes
    # someone EVERY one of whose meals behaves like this one, who would need 29 U a day for the 233 g
    # the simulator feeds him against 12 U for this patient -- more than twice the insulin, and 13 U
    # more than the 16.5 this log actually records for 250 g. That patient does not exist, and no
    # agent is trained on him: ppo_wide scores 99.6% on the whole-day pair and 1.2% on the breakfast
    # one, eating 416 g of rescue sugar a day. Clamping only hid it.
    #
    # So the patient stays the whole-day one and the MEAL carries its own sensitivity, scaled into
    # grams: a 50 g breakfast at 8.0 g/U is, for a patient who doses 19.2 g/U, the same question as
    # 120 g of ordinary carbohydrate. The meal dose is identical (120/19.2 = 50/8.0 = 6.25 U) and
    # the agent never leaves the range it was trained on. Only carbohydrate is scaled, because the
    # per-meal fit is made on dietary carbohydrate alone (keep_kinds in finetune_residual.py).
    #
    # What this trades away: the correction part of the agent's dose now uses the whole-day ISF
    # instead of the meal's fitted one. That is the right side to give up. The fit pins the RATIO
    # far better than either level -- cutting the lunch group in half moved CR by 1.60x and ISF by
    # 1.56x, the same factor -- so the ratio is the part worth carrying into the meal, and the level
    # is the part worth keeping from the whole log. The calculator still uses the fitted pair.
    meal_scale = float(s_day["carb_ratio"]) / float(s["carb_ratio"]) if s["carb_ratio"] else 1.0
    meal_agent = dict(meal)
    meal_agent["carbs_g"] = meal["carbs_g"] * meal_scale
    meal_agent["sugars_g"] = min(meal["sugars_g"] * meal_scale, meal_agent["carbs_g"])
    std = standard_calculator(meal, bg, iob, s, kind)
    if bg < LOW_BG:
        std["dose_U"] = 0.0
    out = {"glucose": bg, "trend_mgdl_h": round(trend), "reading_age_min": round(age),
           "standard": std, "warnings": warnings, "settings": s,
           "calibration": calibration_note(kind, cal, cr_used)}

    # The agent decides the dose; the forecast is the envelope it is not allowed to leave.
    # Its plan, not its first instalment, is what compares with a pen bolus: in env.py the agent
    # injects in instalments every 20-40 minutes, so one question gives one instalment.
    plan_U, agent_later = None, (0.0, 0)
    try:
        out["agent"] = agent_advice(meal_agent, bg, trend, boluses, meals, now, s_day, minutes_to_meal)
        out["agent_plan"] = agent_plan(meal_agent, bg, trend, boluses, meals, now, s_day, minutes_to_meal)
        if abs(meal_scale - 1.0) > 0.01:
            out["agent"]["meal_scaled"] = {"factor": round(meal_scale, 2),
                                           "carbs_g": round(meal_agent["carbs_g"], 1),
                                           "patient_g_per_U": round(float(s_day["carb_ratio"]), 1)}
        plan_U = out["agent_plan"]["with_meal_U"]
        agent_later = (out["agent_plan"]["fpu_U"], out["agent_plan"]["fpu_delay_min"])
    except Exception as e:
        out["agent"] = {"error": str(e)}

    try:
        import glucogym.forecast as forecast
        history = forecast.recent_history(points, now, minutes_ago)
        state = forecast.build_state(bg, trend, boluses, meals, s, exercise_soon, env, history)
        out["insulin_delay_min"] = state["insulin_delay_min"]
        if state["insulin_delay_min"] >= 15:
            # Shown, never acted on: see DELAY_ACTS in forecast.py for the measurement that says so.
            warnings.append(f"The insulin already injected replays as about "
                            f"{state['insulin_delay_min']:.0f} minutes late. On this log that "
                            f"mostly means the glucose is high, not that the insulin is slow, so "
                            f"the dose below does not take it into account.")
        # An agent asked to plan for a patient it was never trained on does not merely lose
        # accuracy: on the fitted breakfast pair its plan was 19.5 U with 117 g of rescue sugar,
        # against 7.3 U from the calculator. Its number stays on the page, because hiding it would
        # hide the problem, but it must not be what the page suggests: with agent_U left out the
        # scenarios fall back to the forecast's own choice, the lowest peak that stays above the
        # floor. Retraining over a range that covers this patient is the real fix.
        sane_ceiling = SANE_PLAN_FACTOR * max(
            std["meal_U"] + max(std.get("correction_U") or 0, 0), 1.0)
        if (out.get("agent") or {}).get("patient", {}).get("clamped"):
            plan_U = None
        elif plan_U is not None and out["agent_plan"]["total_U"] > sane_ceiling:
            warnings.append(
                f"The agent plans {out['agent_plan']['total_U']:.1f} U against the calculator's "
                f"{std['meal_U'] + max(std.get('correction_U') or 0, 0):.1f} U. That is more than "
                f"{SANE_PLAN_FACTOR:.0f} times as much, so it is not what the page suggests here.")
            out["agent"].setdefault("patient", {})["clamped"] = True
            out["agent"]["outside_training"] = True
            plan_U = None
        out["scenarios"] = forecast.scenarios(state, meal, s, env, agent_U=plan_U,
                                              agent_later=agent_later)
        out["no_action"] = forecast.curve(state)
    except Exception as e:
        out["scenarios"] = {"error": f"Forecast not available: {e}"}
    return out
