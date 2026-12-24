"""
Two to three hours of predicted glucose, the dosing scenarios that follow from it, and the advice
the monitor page shows on its own.

What it adds to bolus.py: that module answers "how much insulin for this meal", with the standard
calculator and with the PPO agent. This one answers the two questions that come before and after:

    - what is glucose going to do, with the insulin and the food already on board?
    - and therefore: is it time to take sugar, or to take insulin, before anything has happened yet?

The physiology is NOT re-implemented here. The curves come straight from env.py, the same ones the
simulator and the training use: insulin_on_board for the insulin, absorbed_fraction for the
carbohydrates, Gluco_env.meal_components for the split of a meal into sugars, complex carbohydrates
and fat-protein units. One source, so the page and the agent cannot drift apart.

The one thing that is not physiology is the trend correction. Whatever the sensor is doing right now
that the insulin and the food do not explain -- dawn phenomenon, liver, stress, a sensor settling
down -- is carried forward and allowed to fade with a half-life of 45 minutes. Without it the
forecast ignores the most informative thing on the screen, which is the direction the line is
already going.

Not the LSTM. The hybrid model of finetune_residual.py is a better forecast (25 against 36 mg/dL of
error at two hours), but it needs the five models loaded and the whole feature pipeline. Here the
physiology plus the trend is what runs in a few milliseconds inside the web server.

Research tool only, like the rest of the project: it suggests, it does not decide.
"""

from datetime import datetime

import numpy as np

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import DT, Gluco_env, absorbed_fraction, insulin_on_board

HORIZON_MIN = 180.0          # how far ahead the forecast goes
TREND_HALF_LIFE = 45.0       # minutes: how long the unexplained part of the trend keeps going
TREND_WINDOW = 30.0          # minutes of recent glucose the slope is fitted on
TREND_MIN_SPAN = 10.0        # minutes: below this the readings are too close to carry a slope
TREND_MIN_POINTS = 3         # a slope from two points is a difference, not a trend
MAX_TREND = 150.0            # mg/dL per hour: beyond this it is sensor noise, not physiology
DOSE_STEP = 0.5              # pens: half units
HYPO_FLOOR = 70.0            # mg/dL: a scenario that goes below this is flagged
SAFE_FLOOR = 85.0            # mg/dL: what the prudent scenario is built to stay above
EXERCISE_BOOST = 0.20        # sensitivity raised by a session in the next hours (exercise_isf_boost)

# When to speak up on its own
LOW_THRESHOLD = 75.0         # predicted minimum below which sugar is suggested
HIGH_THRESHOLD = 200.0       # predicted maximum above which insulin is suggested
MIN_UNITS = 1.0              # never suggest less insulin than this
QUIET_MINUTES = 45.0         # between two suggestions of the same kind


# Whether the estimated delay is allowed to change anything, as opposed to only being reported.
# It is False because insulin_delay.py measured it on 224 moments of this log and the estimate did
# not survive the check: the moments it calls late are also the moments with the higher glucose
# (correlation +0.36), and once the starting glucose is held fixed each minute of estimated delay is
# worth -0.013 mg/dL over the next two hours with a standard error of 0.096, that is nothing.
# Inside the 140-250 band the late moments even come down LESS than the punctual ones. So the
# estimate is a restatement of "the glucose is high", and holding a correction back on it would
# withhold insulin exactly where it was needed. Measure again when the log is longer, with isolated
# corrections away from meals; until then this stays off and the number is shown, not acted on.
DELAY_ACTS = False

MAX_DELAY_MIN = 90.0         # the most an injection is assumed to be running late
DELAY_WINDOW_MIN = 90.0      # how far back the glucose is compared with the physiology
DELAY_MIN_IOB = 0.5          # below this there is nothing whose absorption could be late


def estimate_insulin_delay(state, history, now_bg=None):
    """How late the insulin already injected seems to be running, in minutes.

    The same injection is not absorbed at the same speed every time: the site, the temperature and
    the depth all change it. When a correction is slower than the curve says, the glucose has not
    come down YET, and a page that reads that as "the insulin is not working" suggests more insulin
    on top of a dose that is still to arrive. That is the way to stack two doses into one low.

    So the discrepancy is measured instead of assumed: the physiology is replayed over the last
    `DELAY_WINDOW_MIN` minutes for every delay from 0 to `MAX_DELAY_MIN`, each one shifting the age
    of the injections already given, and the delay whose replay lands closest to the glucose that
    was really measured is the one returned. Zero means the insulin is on time, or that there is
    not enough insulin on board for the question to mean anything.

    `history` is the recent glucose, oldest first, as {"min": minutes ago, "mgdl": value}.
    """
    iob = sum(b["dose"] * float(insulin_on_board(b["age"], state["insulin_peak"]))
              for b in state["boluses"])
    past = [p for p in history if 20 <= p["min"] <= DELAY_WINDOW_MIN]
    if iob < DELAY_MIN_IOB or not past:
        return 0.0, 0.0

    def replay(delay):
        # Glucose expected now, starting from each past reading, with the injections `delay` late
        error = 0.0
        for p in past:
            w = p["min"]                       # minutes between that reading and now
            rise = sum(c["grams"] * (absorbed_fraction(c["age"], c["theta"])
                                     - absorbed_fraction(max(c["age"] - w, 0.0), c["theta"]))
                       for c in state["carbs"]) * state["carb_effect"]
            drop = sum(b["dose"] * (insulin_on_board(max(b["age"] - w - delay, 0.0), state["insulin_peak"])
                                    - insulin_on_board(max(b["age"] - delay, 0.0), state["insulin_peak"]))
                       for b in state["boluses"]) * state["isf"]
            error += (p["mgdl"] + rise - drop - state["bg"]) ** 2
        return error / len(past)

    best = min(np.arange(0.0, MAX_DELAY_MIN + 1, 5.0), key=replay)
    gain = replay(0.0) - replay(best)          # how much the delay explains that zero does not
    return float(best), float(gain)


def recent_slope(points_history, now, minutes_ago, bg=None):
    """The slope of the recent glucose, in mg/dL per hour.

    Fitted by weighted least squares over the last `TREND_WINDOW` minutes, with the weight of a
    reading halving every 20 minutes, so the newest part of the window decides most of it.

    It replaces a two-point difference between the current reading and the oldest one still inside
    a hard window. That difference moves in jumps: when the oldest reading falls out of the window
    the baseline changes abruptly, and with it the slope. The slope is then carried forward with a
    half-life of `TREND_HALF_LIFE`, which multiplies it by about 1.05 hours, so every 100 mg/dL per
    hour of slope error becomes 105 mg/dL on the predicted peak. Two forecasts two minutes apart,
    on the same reading, could differ by more than 100 mg/dL -- and the dose suggested with them.

    Three guards: at least `TREND_MIN_POINTS` readings, a real span of at least `TREND_MIN_SPAN`
    minutes, and the result clipped to +/-`MAX_TREND`, which is well past anything physiological.
    Zero when there is not enough to fit, which makes the forecast pure physiology rather than an
    extrapolation of noise.
    """
    window = []
    for p in points_history:
        try:
            a = minutes_ago(datetime.fromisoformat(p["t"]), now)
            value = float(p["mgdl"])
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= a <= TREND_WINDOW:
            window.append((a, value))
    if bg is not None and not any(abs(a) < 1e-9 for a, _ in window):
        window.append((0.0, float(bg)))
    if len(window) < TREND_MIN_POINTS:
        return 0.0
    ages = np.array([a for a, _ in window])
    if ages.max() - ages.min() < TREND_MIN_SPAN:
        return 0.0
    values = np.array([v for _, v in window])
    weights = 0.5 ** (ages / 20.0)
    slope = np.polyfit(-ages, values, 1, w=weights)[0] * 60      # -ages: time forward, not back
    return float(np.clip(slope, -MAX_TREND, MAX_TREND))


def build_state(bg, trend, boluses, meals, settings, exercise_soon=False, env=None, history=None):
    """
    Everything the forecast needs, from what bolus.active_events already returns.

    `boluses` are {dose, age} and `meals` are event rows with an `age`, exactly as that function
    gives them, so the two modules read the log in one place only.
    """
    env = env or Gluco_env()
    carbs = []
    for m in meals:
        age = float(m["age"])
        if m["type"] == "sugar":
            grams = float(m.get("carbs_g") or 0)
            if grams > 0 and age < 180:
                carbs.append({"grams": grams, "theta": env.theta_rescue, "age": age})
            continue
        if age >= 480:
            continue
        parts = env.meal_components(*(float(m.get(k) or 0) for k in
                                      ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")))
        for _, grams, theta, _ in parts:
            if grams > 0:
                carbs.append({"grams": grams, "theta": theta, "age": age})
    isf = float(settings["isf"]) * (1 + EXERCISE_BOOST if exercise_soon else 1)
    state = {
        "bg": float(bg),
        "trend": float(trend),
        "boluses": [{"dose": float(b["dose"]), "age": float(b["age"])} for b in boluses
                    if float(b["age"]) < 360],
        "carbs": carbs,
        "isf": isf,
        "carb_effect": isf / float(settings["carb_ratio"]),
        "insulin_peak": float(env.insulin_peak),
        "exercise_soon": bool(exercise_soon),
        "insulin_delay_min": 0.0,
    }
    if history:
        delay, _ = estimate_insulin_delay(state, history)
        state["insulin_delay_min"] = delay
        if delay > 0 and DELAY_ACTS:
            # The injections are treated as younger than the clock says, which is what "late" means
            for b in state["boluses"]:
                b["age"] = max(0.0, b["age"] - delay)
    return state


def _absorbed(carbs, extra, a, b, meal_delay=0.0):
    """Grams absorbed between minute a and minute b of the forecast."""
    total = 0.0
    for c in carbs:
        total += c["grams"] * (absorbed_fraction(c["age"] + b, c["theta"])
                               - absorbed_fraction(c["age"] + a, c["theta"]))
    for c in extra:
        if c["grams"] > 0 and b > meal_delay:
            total += c["grams"] * (absorbed_fraction(b - meal_delay, c["theta"])
                                   - absorbed_fraction(max(a - meal_delay, 0.0), c["theta"]))
    return total


def _acted(boluses, peak, extra, a, b):
    """Units that act between minute a and minute b of the forecast.

    `extra` is the list of doses not yet given, each {"units", "delay"}: a dose planned for later
    simply starts acting later, which is the whole point of splitting the fat-protein share off.
    """
    total = 0.0
    for x in boluses:
        total += x["dose"] * (insulin_on_board(x["age"] + a, peak) - insulin_on_board(x["age"] + b, peak))
    for x in extra:
        units, delay = x["units"], x["delay"]
        if units > 0 and b - delay > 0:
            total += units * (insulin_on_board(max(a - delay, 0.0), peak)
                              - insulin_on_board(b - delay, peak))
    return float(total)


def curve(state, extra_units=0.0, delay=0.0, extra_carbs=(), horizon=HORIZON_MIN, meal_delay=0.0,
          extra_doses=()):
    """
    The predicted glucose, every 5 minutes, with an optional dose and meal added now.

    `delay` moves the DOSE later, `meal_delay` moves the MEAL later. A pre-bolus is the second one:
    the insulin goes in now and the food follows a quarter of an hour afterwards, which is the one
    change that lowers the peak without changing the dose.

    `extra_doses` is a whole plan instead of a single dose: a list of {"units", "delay"}, used for
    the fat-protein share, which is given hours after the meal and not with it.
    """
    extra_carbs = list(extra_carbs)
    extra = [{"units": float(extra_units), "delay": float(delay)}] + [
        {"units": float(d["units"]), "delay": float(d["delay"])} for d in extra_doses]
    peak = state["insulin_peak"]
    # What the physiology says is happening right now, mg/dL per hour
    phys_now = (_absorbed(state["carbs"], [], 0, DT) * state["carb_effect"]
                - _acted(state["boluses"], peak, [], 0, DT) * state["isf"]) * 60 / DT
    unexplained = state["trend"] - phys_now

    bg = state["bg"]
    points = [{"min": 0.0, "mgdl": round(bg, 1)}]
    t = 0.0
    while t < horizon:
        rise = _absorbed(state["carbs"], extra_carbs, t, t + DT, meal_delay) * state["carb_effect"]
        drop = _acted(state["boluses"], peak, extra, t, t + DT) * state["isf"]
        drift = unexplained * 0.5 ** (t / TREND_HALF_LIFE) * DT / 60
        bg = float(np.clip(bg + rise - drop + drift, 20, 500))
        t += DT
        points.append({"min": t, "mgdl": round(bg, 1)})
    return points


def summarize(points):
    values = [p["mgdl"] for p in points]
    return {"min": min(values), "max": max(values), "end": values[-1],
            "first_below_70": _first(points, lambda v: v < HYPO_FLOOR),
            "first_above_180": _first(points, lambda v: v > 180)}


def _first(points, test):
    for p in points:
        if test(p["mgdl"]):
            return p["min"]
    return None


def clip_to_safe(state, units, parts, floor=HYPO_FLOOR):
    """The agent's dose, lowered in half units until the forecast no longer goes under `floor`.

    This is the whole safety envelope around the agent: it can decide the dose, it cannot decide to
    end below 70 mg/dL. Returns the dose and how much was taken off it.
    """
    units = max(0.0, float(units))
    cut = 0.0
    while units > 0 and summarize(curve(state, units, 0.0, parts))["min"] < floor:
        units -= DOSE_STEP
        cut += DOSE_STEP
    return units, cut


def scenarios(state, meal, settings, env=None, agent_U=None, agent_later=(0.0, 0)):
    """
    Three ways of dosing the same situation, each one with what the forecast says it leads to.

    They are not three multiples of one number. Each is searched for with the forecast itself:

        prudent    the largest dose that is not predicted to go below 85 mg/dL
        standard   what a clinical bolus calculator gives
        pre-bolus  the same dose taken 15 minutes before eating (or, with no meal, half a unit more)

    The one marked `best` is the lowest predicted peak among those that stay above 70.
    """
    env = env or Gluco_env()
    parts = [{"grams": g, "theta": th} for _, g, th, _ in
             env.meal_components(*(float(meal.get(k) or 0) for k in
                                   ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")))]
    has_meal = any(float(meal.get(k) or 0) > 0 for k in ("carbs_g", "protein_g", "fat_g"))

    iob = sum(b["dose"] * float(insulin_on_board(b["age"], state["insulin_peak"]))
              for b in state["boluses"])
    meal_u = float(meal.get("carbs_g") or 0) / float(settings["carb_ratio"])
    correction = (state["bg"] - float(settings["target"])) / state["isf"]
    standard = max(0.0, np.floor((meal_u + correction - iob) / DOSE_STEP) * DOSE_STEP)

    def make(name, detail, units, delay, meal_delay=0.0, extra_doses=()):
        points = curve(state, units, delay, parts, meal_delay=meal_delay, extra_doses=extra_doses)
        s = summarize(points)
        warning = None
        if s["min"] < HYPO_FLOOR:
            when = s["first_below_70"]
            warning = f"predicted to go below {HYPO_FLOOR:.0f} mg/dL" + (f" in about {when:.0f} min" if when else "")
        elif s["max"] > 250:
            warning = "predicted to go over 250 mg/dL"
        return {"name": name, "detail": detail, "dose_U": round(float(units), 2),
                "delay_min": delay, "meal_delay_min": meal_delay,
                "later_U": round(float(sum(d["units"] for d in extra_doses)), 2),
                "later_min": int(extra_doses[0]["delay"]) if extra_doses else 0,
                "summary": s, "points": points, "warning": warning}

    prudent = standard
    while prudent > 0 and summarize(curve(state, prudent, 0, parts))["min"] < SAFE_FLOOR:
        prudent -= DOSE_STEP
    cut = prudent < standard
    if not cut:
        prudent = max(0.0, standard - DOSE_STEP)      # keep the three options distinct

    out = []
    agent_cut = 0.0
    if agent_U is not None:
        # The agent decides the dose; the forecast only stops it from ending below 70 mg/dL
        safe_dose, agent_cut = clip_to_safe(state, agent_U, parts)
        later_U, later_min = float(agent_later[0] or 0), int(agent_later[1] or 0)
        detail = "the trained agent's own decision"
        if later_U:
            detail += f", plus {later_U:g} U in {later_min / 60:.1f} h for the fat and protein"
        if agent_cut:
            detail += f", cut by {agent_cut:g} U to stay above {HYPO_FLOOR:.0f} mg/dL"
        later_doses = [{"units": later_U, "delay": later_min}] if later_U else ()
        out.append(make("Agent", detail, safe_dose, 0, extra_doses=later_doses))

    out += [make("Prudent",
                 "the largest dose that stays above 85 mg/dL" if cut
                 else "half a unit less: a softer landing, a higher peak", prudent, 0),
            make("Standard", "carbs / ratio + correction - insulin on board", standard, 0)]
    if agent_U is None:
        if has_meal:
            out.append(make("Pre-bolus", "the same dose, with the meal 15 minutes later",
                            standard, 0, meal_delay=15))
        else:
            out.append(make("Firmer", "half a unit more than the correction", standard + DOSE_STEP, 0))

    if agent_U is not None:
        # The agent is the suggestion unless its own forecast refuses it
        best = 0 if out[0]["summary"]["min"] >= HYPO_FLOOR else 1
    else:
        safe = [i for i, sc in enumerate(out) if sc["summary"]["min"] >= HYPO_FLOOR]
        best = min(safe, key=lambda i: (out[i]["summary"]["max"], out[i]["dose_U"])) if safe else 0
    return {"list": out, "best": best, "standard_U": float(standard), "iob_U": round(iob, 2),
            "decided_by": "agent" if agent_U is not None and best == 0 else "forecast",
            "agent_cut_U": float(agent_cut)}


def suggestion(state, settings, points=None, agent_U=None):
    """
    What to do right now with nothing else happening, or None when there is nothing to do.

    This is the part that makes the page speak first. The alarms of the monitor fire when glucose
    has ALREADY crossed a threshold; this fires when the forecast says it is about to, which is the
    only way to be in time: sugar takes about 15 minutes to work, insulin about an hour.

    Three rules it never breaks: sugar comes before insulin, because the low is the urgent one; it
    never suggests insulin that the insulin already on board would make unnecessary; and it never
    suggests a dose that its own forecast says would end below 70.
    """
    points = points or curve(state)
    s = summarize(points)

    if s["min"] < LOW_THRESHOLD:
        missing = max(LOW_THRESHOLD + 10 - s["min"], 0)
        grams = float(np.clip(np.ceil(missing / max(state["carb_effect"], 0.1) / 5) * 5, 5, 40))
        when = s["first_below_70"] or _first(points, lambda v: v < LOW_THRESHOLD)
        timing = f" in about {when:.0f} minutes" if when else ""
        return {"kind": "sugar", "amount": grams,
                "message": f"Sugar: about {grams:.0f} g. Glucose is predicted to fall to "
                           f"{s['min']:.0f} mg/dL{timing}.",
                "predicted": s["min"], "summary": s}

    delay = state.get("insulin_delay_min", 0.0)
    if DELAY_ACTS and s["max"] > HIGH_THRESHOLD and state["bg"] > 140 and delay >= 15:
        # The glucose has not come down yet, but the replay says the insulin is running late, not
        # missing. Suggesting more here is how two doses end up stacked into one low.
        return {"kind": "wait", "amount": 0.0, "decided_by": "delay",
                "message": f"No insulin: the dose already given looks about {delay:.0f} minutes "
                           f"late, not missing. Glucose should start falling on its own.",
                "predicted": s["max"], "summary": s, "delay_min": delay}

    if s["max"] > HIGH_THRESHOLD and state["bg"] > 140:
        iob = sum(b["dose"] * float(insulin_on_board(b["age"], state["insulin_peak"]))
                  for b in state["boluses"])
        # The dose is the ordinary correction on the value measured NOW, not on the predicted one:
        # the forecast decides WHETHER to say something, the clinical formula decides how much.
        # Correcting a predicted peak would stack a dose on top of a rise that has not happened.
        clinical = max(0.0, np.floor(((state["bg"] - float(settings["target"])) / state["isf"] - iob)
                                     / DOSE_STEP) * DOSE_STEP)
        source = "calculator"
        needed = clinical
        if agent_U is not None and agent_U > 0:
            # The agent decides the correction as well; the envelope below still applies to it
            needed, _ = clip_to_safe(state, agent_U, ())
            source = "agent"
        if needed < MIN_UNITS:
            return None
        after = summarize(curve(state, needed))
        if after["min"] < HYPO_FLOOR:
            return None
        when = s["first_above_180"]
        timing = f" in about {when:.0f} minutes" if when else ""
        return {"kind": "insulin", "amount": float(needed), "decided_by": source,
                "agent_U": None if agent_U is None else float(agent_U),
                "calculator_U": float(clinical),
                "message": f"Insulin: about {needed:.1f} U. Glucose is predicted to reach "
                           f"{s['max']:.0f} mg/dL{timing}."
                           + (f" The agent asks for {needed:.1f} U, the calculator for "
                              f"{clinical:.1f} U." if source == "agent" and needed != clinical else ""),
                "predicted": s["max"], "summary": s, "after": after}
    return None


def recent_history(points, now, minutes_ago):
    """The last hour and a half of glucose, oldest first, as the delay estimator wants it."""
    out = []
    for p in points:
        try:
            age = minutes_ago(datetime.fromisoformat(p["t"]), now)
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= age <= DELAY_WINDOW_MIN:
            out.append({"min": float(age), "mgdl": float(p["mgdl"])})
    return sorted(out, key=lambda p: -p["min"])


def watch(current, points_history, events, settings, now=None, exercise_soon=False):
    """
    The whole thing in one call, for the page: the forecast of doing nothing, and the advice.

    Returns None when there is nothing to work with (no reading, or settings not filled in).
    """
    import glucogym.bolus as bolus

    if not current or not all(k in settings for k in ("carb_ratio", "isf", "target")):
        return None
    now = now or datetime.now().astimezone()
    bg = float(current["mgdl"])
    age = bolus.minutes_ago(datetime.fromisoformat(current["t"]), now)
    trend = recent_slope(points_history, now, bolus.minutes_ago, bg if age <= 5 else None)

    env = Gluco_env()
    boluses, meals, _ = bolus.active_events(events, now, env.insulin_peak)
    history = recent_history(points_history, now, bolus.minutes_ago)
    state = build_state(bg, trend, boluses, meals, settings, exercise_soon, env, history)
    points = curve(state)
    out = {"forecast": points, "summary": summarize(points), "trend_mgdl_h": round(trend),
           "reading_age_min": round(age), "stale": age > 15,
           "insulin_delay_min": state["insulin_delay_min"]}
    if age <= 20:                       # an old reading is not worth advising on
        # Ask the agent what it would inject right now, with no meal announced. If it cannot be
        # loaded (no stable_baselines3, no saved agent) the clinical formula decides instead.
        agent_U = None
        try:
            empty = dict.fromkeys(("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g"), 0.0)
            ag = bolus.agent_advice(empty, bg, trend, boluses, meals, now, settings)
            agent_U = ag["dose_U"]
            out["agent"] = {"dose_U": ag["dose_U"], "sugar_g": ag["sugar_g"],
                            "outside_training": ag["outside_training"]}
        except Exception as e:
            out["agent"] = {"error": str(e)}
        out["suggestion"] = suggestion(state, settings, points, agent_U)
    return out
