"""
Works out CR and ISF from the user's own log, and says when each one is ready to be used.

    python -m glucogym.calibration              the report
    python -m glucogym.calibration --force      refit even if the cache is current
    python -m glucogym.calibration --json       the raw result

The point is that nobody should have to run an analysis script and read a table of coefficients.
The program keeps fitting its own parameters as meals are logged, and announces each one when it
has earned the right to be used:

    breakfast   READY    9.6 g per U   from 20 meals, the method's own error 20%
    lunch       not yet  19.1 g per U  error 47%: about 60 more lunches would settle it
    dinner      not yet  the fit is outside what a body does, so it is not offered

WHEN IS A VALUE READY

Three things have to hold at once, and the third is the one usually forgotten.

1. Enough meals of that kind: MIN_MEALS. Below that the fit has nothing to work with.
2. The method's own error is small enough: MAX_NOISE. That error is not a guess, it is measured
   by cutting the group in half and fitting each half separately -- two halves of the same group
   cannot differ because of the meal, so what they differ by is the method.
3. The value is far enough from the global one to be worth using. A per-meal ratio that sits
   within its own error of the global ratio buys nothing and adds a way to be wrong, so it is not
   offered even when the first two hold.

When a value is not ready the report says how many more meals of that kind would settle it. The
error of a least-squares fit falls with the square root of the data, so a group whose error is
twice the target needs about four times the meals; that is the arithmetic behind the number, and
it is an estimate of the order of magnitude, not a promise.

The fit takes about fifteen seconds over a log of this size, which is fine once a day and far too
slow for a web request, so the result is cached in data/calibration.json and recomputed only when
the event log has changed.

Research tool, like the rest of the project. A ready value is a number this log supports, to be
shown to a diabetologist -- never a dose, and never a reason to override what they told you.
"""

import argparse
import json
import os
import time

MIN_MEALS = 12           # meals of one kind before its fit is worth reading
RECENT_DAYS = 120        # only meals this recent are fitted: sensitivity drifts, so old ones go
DRIFT_MIN_MEALS = 8      # meals on EACH side before the older half and the newer half are compared
MAX_AGE_H = 24.0         # a cached fit older than this is redone even if nothing was logged
KEEP_HISTORY = 60        # past values kept in the cache, so the drift is visible over months
MAX_NOISE = 0.25         # the method's own error has to be at or below this
CR_SANE = (0.5, 12.0)    # mg/dL per gram: outside this the fit failed, it is not the body
ISF_SANE = (3.0, 150.0)  # mg/dL per unit
# Hours after a meal that belong to it. Rapid insulin acts for 360 minutes (env.insulin_duration),
# so anything shorter cuts the fit off while the dose is still working, and the measured error rises
# for that reason alone: breakfast reads 33% at 5 h, 29% at 6 and 20% at 8. Past 8 nothing moves
# (8, 11 and 14 h give the same 9.6 g/U at the same 20%) because the window is then capped by the
# next meal instead. The fitted VALUE is the same at every window; only the error changes, which is
# what makes 8 a physiological choice rather than a convenient one.
# Time to come back to the pre-meal glucose, measured alongside the ratio. Separate thresholds
# from the fit's: a meal has to actually rise before there is anything to time.
MIN_CARBS_FOR_RECOVERY = 20.0
RECOVERY_RISE = 15.0     # mg/dL of climb before a meal counts as an excursion at all
RECOVERY_MAX_H = 10.0    # stop watching here even if the next meal is further off

WINDOW_H = 8.0

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data", "calibration.json")
EVENTS = os.path.join(ROOT, "data", "events.csv")

KINDS = {"breakfast": "breakfast|colazione", "lunch": "lunch|pranzo", "dinner": "dinner|cena"}


def _fit_all(events_path, libre_csv, window_h, recent_days):
    """The fitting itself. Imported here, not at module level: it pulls in torch and the training
    code, and bolus.py must stay light enough to answer a web request."""
    # analysis.parameters BEFORE numpy and pandas, and before anything that pulls them in: on
    # Windows torch has to be imported before them or loading c10.dll fails with WinError 1114, and
    # analysis.parameters is what imports torch (it does so first thing, for exactly this reason).
    # Importing it after numpy here was enough to break `python -m glucogym.calibration` on Windows
    # while the same code ran fine on Linux, where the order does not matter.
    from analysis.parameters import fit_both, half_noise, meal_windows, windows

    import numpy as np
    import pandas as pd

    from analysis.recovery import kaplan_meier, measure, observable, returned_by
    from data_io.dataset import load_events
    from data_io.load_libre import load_libre
    from glucogym.env import Gluco_env
    from training.finetune import event_table
    from training.finetune_residual import HORIZON_STEPS, fit_parameters, physiology_terms

    glucose, _ = load_libre(libre_csv)
    events = load_events(events_path)
    env = Gluco_env()
    table, complete = event_table(glucose, events)
    # Only the dietary carbohydrate goes into the ratio. meal_components also returns the fat and
    # protein share as carbohydrate-equivalent grams, and including it would make this a ratio per
    # EQUIVALENT gram -- which standard_calculator, that multiplies the meal's real carbohydrates
    # by it and reports fat and protein separately, would then be using as if it were per gram of
    # carbohydrate. The inflation is 1.32x at breakfast and 1.48x at dinner, so the error is not
    # uniform: it is largest exactly where the fat and protein are.
    carb_term, insulin_term = physiology_terms(table, events, env, keep_kinds=("carbs",))
    _, (cr0, isf0), _ = fit_parameters(table, carb_term, insulin_term)

    cgm = table["cgm"].to_numpy(dtype="float32")
    last = len(table) - HORIZON_STEPS
    usable = table["usable"].to_numpy()[:last] & np.isfinite(cgm[:last])
    index = table.index

    meals = events[events["type"] == "meal"].copy()
    meals["kind"] = ""
    for kind, pattern in KINDS.items():
        meals.loc[meals["name"].str.lower().str.contains(pattern, na=False), "kind"] = kind
    starts, stops = meal_windows(meals, index, last, window_h)
    meals = meals.sort_values("timestamp").reset_index(drop=True)
    meals["win_start"], meals["win_stop"] = starts, stops

    # Was anything eaten earlier the same day? Insulin sensitivity is not the same on an empty
    # stomach as after a meal, and the clock alone does not say which of the two a lunch is: a
    # lunch at 14:00 after breakfast and a lunch at 14:00 that is the day's first meal are
    # different situations. Taken from the log rather than from the hour, so a late breakfast or a
    # skipped one lands in the right group.
    day = meals["timestamp"].dt.date
    first_of_day = meals.groupby(day)["timestamp"].transform("min")
    meals["fasted"] = meals["timestamp"] <= first_of_day

    def fit_meals(sub):
        """CR, ISF and the method's own error over whatever set of meals is handed in."""
        if sub.empty:
            return {"meals": 0, "CR_mgdl_per_g": None, "ISF_mgdl_per_U": None,
                    "noise": None, "points": 0}
        rows = np.flatnonzero(usable & windows(index, sub["win_start"], sub["win_stop"], last))
        if not len(rows):
            return {"meals": int(len(sub)), "CR_mgdl_per_g": None, "ISF_mgdl_per_U": None,
                    "noise": None, "points": 0}
        cr, isf, n = fit_both(rows, cgm, carb_term, insulin_term)
        cr_noise, _ = half_noise(rows, cgm, carb_term, insulin_term)
        return {"meals": int(len(sub)),
                "CR_mgdl_per_g": None if not np.isfinite(cr) else round(float(cr), 3),
                "ISF_mgdl_per_U": None if not np.isfinite(isf) else round(float(isf), 1),
                "noise": None if not np.isfinite(cr_noise) else round(float(cr_noise), 3),
                "points": int(n)}

    # Only the recent past is fitted. Sensitivity drifts -- with the season, with training, with
    # weight -- so a fit over an ever-growing log would answer more and more slowly as the old
    # months outvoted the present. Everything before the window is dropped rather than downweighted,
    # which is cruder than an exponential decay but says exactly what went into the number.
    newest = meals["timestamp"].max()
    cutoff = newest - pd.Timedelta(days=recent_days)
    recent = meals[meals["timestamp"] >= cutoff]
    dropped = int(len(meals) - len(recent))

    groups = {}
    for kind in KINDS:
        sub = recent[recent["kind"] == kind].sort_values("timestamp")
        g = fit_meals(sub)
        # Has it MOVED? The newer half of these meals against the older half. Two halves split by
        # time can differ for a real reason, unlike the interleaved halves that measure the noise,
        # so the comparison is against that noise and needs enough meals on each side to mean
        # anything. Below that it reports that it cannot tell, which is not the same as "stable".
        half = len(sub) // 2
        g["drift"] = None
        if half >= DRIFT_MIN_MEALS:
            older, newer = fit_meals(sub.iloc[:half]), fit_meals(sub.iloc[half:])
            pair = []
            for part in (older, newer):
                cr_p, isf_p = part["CR_mgdl_per_g"], part["ISF_mgdl_per_U"]
                pair.append(round(isf_p / cr_p, 1) if cr_p and isf_p and cr_p > 0 else None)
            if all(pair):
                g["drift"] = {"older_g_per_U": pair[0], "newer_g_per_U": pair[1],
                              "older_meals": older["meals"], "newer_meals": newer["meals"],
                              "from": str(sub["timestamp"].iloc[0].date()),
                              "to": str(sub["timestamp"].iloc[-1].date())}
        groups[kind] = g

    # The same lunch, split by whether the day had already started. Kept beside the plain `lunch`
    # row rather than replacing it: with few fasted lunches the split cannot be ready, and the
    # readiness rule is what decides when -- if ever -- it is worth telling them apart.
    for label, mask in (("lunch after breakfast", (recent["kind"] == "lunch") & ~recent["fasted"]),
                        ("lunch, nothing before", (recent["kind"] == "lunch") & recent["fasted"])):
        g = fit_meals(recent[mask].sort_values("timestamp"))
        g["drift"] = None
        g["derived_from"] = "lunch"
        groups[label] = g

    # How long it takes to come back, which CR and ISF do not say. A meal can take the right dose
    # and still sit high for hours, and the two questions have different answers here: breakfast is
    # the meal with the most insulin per gram and the earliest peak, and still the slowest return.
    # Measured with censoring, because the next meal usually closes the window before the glucose
    # is back: `returned` counts only what was actually seen, `watched` everything timed.
    try:
        timed, _ = measure(events, glucose, MIN_CARBS_FOR_RECOVERY, RECOVERY_RISE, RECOVERY_MAX_H)
    except Exception:
        timed = None
    for kind in list(KINDS):
        sub = None if timed is None or timed.empty else timed[timed["kind"] == kind]
        if sub is None or sub.empty:
            groups[kind]["recovery"] = None
            continue
        curve = kaplan_meier(sub)
        back_2, seen_2 = observable(sub, 2.0)
        done = sub[sub["returned"]]
        groups[kind]["recovery"] = {
            "watched": int(len(sub)), "returned": int(sub["returned"].sum()),
            "peak_h": round(float(sub["rise_h"].median()), 1),
            "fastest_h": round(float(done["t_h"].min()), 1) if len(done) else None,
            # The fraction back within two hours is the honest cross-meal comparison: a window that
            # closes early hides a LATE return, never an early one, so this number needs no model.
            "fast_back": back_2, "fast_of": seen_2,
            "back_by_4h": round(returned_by(curve, 4.0), 2),
            "back_by_6h": round(returned_by(curve, 6.0), 2)}

    return {"global": {"CR_mgdl_per_g": round(float(cr0), 3), "ISF_mgdl_per_U": round(float(isf0), 1),
                       "g_per_U": round(float(isf0 / cr0), 1), "days": int(len(complete))},
            "groups": groups, "window_h": window_h, "fitted_at": time.time(),
            "recent_days": recent_days, "meals_dropped_as_old": dropped,
            "fitted_from": str(cutoff.date()), "fitted_to": str(newest.date())}


def judge(group, global_g_per_U):
    """Ready or not, and if not, what is missing and roughly how much more it would take."""
    cr, isf, n, noise = (group["CR_mgdl_per_g"], group["ISF_mgdl_per_U"],
                         group["meals"], group["noise"])
    out = dict(group)
    out["g_per_U"] = None
    if cr is None or isf is None or not (CR_SANE[0] <= cr <= CR_SANE[1]) \
            or not (ISF_SANE[0] <= isf <= ISF_SANE[1]):
        out["status"] = "unusable"
        out["why"] = "the fit landed outside what a body does, so it is not offered"
        return out

    out["g_per_U"] = round(isf / cr, 1)
    # Whether it is moving is worth knowing whether or not the value is ready to be used, so it is
    # settled here, before any of the branches below can return early.
    out["moving"] = drift_verdict(group.get("drift"), noise)
    if n < MIN_MEALS:
        out["status"] = "waiting"
        out["needs"] = MIN_MEALS - n
        out["why"] = f"{MIN_MEALS - n} more of these meals before the fit is worth reading"
        return out
    if noise is None:
        out["status"] = "waiting"
        out["why"] = "not enough data yet to measure the method's own error on this group"
        return out
    if noise > MAX_NOISE:
        # least squares improves with the square root of the data
        needed = max(1, int(round(n * (noise / MAX_NOISE) ** 2)) - n)
        out["status"] = "waiting"
        out["needs"] = needed
        out["why"] = (f"the method's own error is {noise * 100:.0f}%: about {needed} more of these "
                      f"meals would bring it to {MAX_NOISE * 100:.0f}%")
        return out
    if abs(out["g_per_U"] / global_g_per_U - 1) <= noise:
        out["status"] = "same as global"
        out["why"] = (f"{out['g_per_U']} g/U is within its own error of the overall "
                      f"{global_g_per_U} g/U, so a separate value would buy nothing")
        return out
    out["status"] = "ready"
    out["why"] = (f"{n} meals, the method's own error {noise * 100:.0f}%, and "
                  f"{out['g_per_U']} g/U is clear of the overall {global_g_per_U} g/U")
    return out


def drift_verdict(drift, noise):
    """Whether the newer meals say something different from the older ones, against the noise."""
    if not drift:
        return {"known": False,
                "why": f"fewer than {DRIFT_MIN_MEALS} meals on each side of the split: this log "
                       "cannot yet say whether the value is moving"}
    old_v, new_v = drift["older_g_per_U"], drift["newer_g_per_U"]
    change = new_v / old_v - 1
    moved = abs(change) > (noise or 0)
    return {"known": True, "older_g_per_U": old_v, "newer_g_per_U": new_v,
            "change_pct": round(change * 100, 1), "moved": moved,
            "why": (f"the newer {drift['newer_meals']} meals give {new_v} g/U against {old_v} from "
                    f"the older {drift['older_meals']}, a change of {change * 100:+.0f}% against a "
                    f"method error of {(noise or 0) * 100:.0f}%"
                    + (": it is moving, so the value will keep following it"
                       if moved else ": inside the noise, so it is holding steady"))}


def calibrate(events_path=EVENTS, libre_csv=None, cache=CACHE, force=False, window_h=WINDOW_H,
              recent_days=RECENT_DAYS):
    """
    The cached result, refitted when the log has changed OR when the cache has gone stale.

    The age check is what keeps the numbers alive. The window of meals that gets fitted is measured
    back from the newest meal, so it moves on its own as days pass; without an expiry a cache
    written once would keep answering with a window that no longer matches the calendar. Nothing
    here is ever final: every run replaces the value and files the old one under `history`.
    """
    # FIRST, before any import that pulls in numpy or pandas -- load_libre on the next line does.
    # On Windows torch has to be loaded before them or c10.dll fails with WinError 1114. It is not
    # at module level because bolus.py imports this module to answer every web request and must stay
    # light; that path goes through cached(), which is plain json and never reaches here.
    import torch  # noqa: F401  (imported for its side effect on Windows)

    from data_io.load_libre import GLUCOSE_FILE
    libre_csv = libre_csv or os.path.join(ROOT, GLUCOSE_FILE)
    stamp = max((os.path.getmtime(p) for p in (events_path, libre_csv) if os.path.exists(p)),
                default=0.0)
    previous, history = None, []
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as f:
                previous = json.load(f)
            history = previous.get("history") or []
            fresh = (time.time() - previous.get("fitted_at", 0)) / 3600 < MAX_AGE_H
            if not force and previous.get("log_stamp") == stamp and fresh:
                return previous
        except (ValueError, OSError):
            previous = None

    result = _fit_all(events_path, libre_csv, window_h, recent_days)
    result["log_stamp"] = stamp
    g = result["global"]["g_per_U"]
    result["groups"] = {k: judge(v, g) for k, v in result["groups"].items()}
    # A derived group never doses anything. `carb_ratio_for` is handed the meal's own name, so
    # "lunch after breakfast" could not be matched anyway, and listing it as in use would claim a
    # split the calculator does not make.
    result["ready"] = {k: v["g_per_U"] for k, v in result["groups"].items()
                       if v["status"] == "ready" and not v.get("derived_from")}
    # The ISF of the same fit, kept beside it. CR and ISF come out of ONE least-squares solve and
    # are not independent: the data pins their ratio down far better than either on its own, so
    # taking the fitted g/U while leaving ISF at whatever the settings say builds a patient that
    # no fit ever produced. Stored separately only so that `ready` keeps its shape for older
    # callers; `settings_for` is what should be used.
    result["ready_isf"] = {k: result["groups"][k]["ISF_mgdl_per_U"] for k in result["ready"]}

    # Yesterday's answer is kept, not overwritten: the point is to see the parameters move.
    if previous:
        history = history + [{"fitted_at": previous.get("fitted_at"),
                              "fitted_to": previous.get("fitted_to"),
                              "values": {k: v.get("g_per_U") for k, v in
                                         (previous.get("groups") or {}).items()},
                              "ready": sorted((previous.get("ready") or {}).keys())}]
    result["history"] = history[-KEEP_HISTORY:]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return result


def cached(cache=CACHE):
    """The last result, read from disk and nothing more.

    bolus.py answers web requests and must never trigger a fit: fitting takes ten seconds or so,
    which would stall the page the first time a meal is logged. It reads what is there; keeping it
    current is the job of `python -m glucogym.calibration`.
    """
    try:
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def carb_ratio_for(kind, result, fallback):
    """The ratio to dose this meal with: the meal's own once it is ready, otherwise the global."""
    g = (result or {}).get("ready", {}).get((kind or "").lower())
    return float(g) if g else float(fallback)


def settings_for(kind, result, settings):
    """`settings` with the carb ratio AND the ISF of this meal's fit, when that fit is ready.

    Both or neither. Replacing only the ratio leaves the correction arithmetic running on an ISF
    from a different source, and the simulated patient the agent plans against -- whose carbohydrate
    sensitivity is ISF/carb_ratio -- ends up a mixture of the two. For breakfast that mixture reads
    2.5 mg/dL per gram where the fit says 3.8, and the agent is not told it is out of its depth.
    """
    key = (kind or "").lower()
    ratio = (result or {}).get("ready", {}).get(key)
    isf = (result or {}).get("ready_isf", {}).get(key)
    if not ratio or not isf:
        return dict(settings)
    return dict(settings, carb_ratio=float(ratio), isf=float(isf))


def report(result):
    """The lines a user should see. Returned as a list so a page can show the same text."""
    g = result["global"]
    lines = [f"Overall, from {g['days']} complete days: {g['g_per_U']} g per unit "
             f"(ISF {g['ISF_mgdl_per_U']} mg/dL per U).",
             f"Fitted on meals from {result.get('fitted_from')} to {result.get('fitted_to')}"
             f" (the last {result.get('recent_days')} days"
             + (f", {result['meals_dropped_as_old']} older meals left out"
                if result.get("meals_dropped_as_old") else "") + ")."]
    for kind, v in result["groups"].items():
        if v.get("derived_from"):
            continue
        if v["status"] == "ready":
            lines.append(f"{kind:<10} READY    {v['g_per_U']} g per U, ISF {v['ISF_mgdl_per_U']} "
                         f"— {v['why']}")
        elif v["status"] == "same as global":
            lines.append(f"{kind:<10} global   {v['why']}")
        elif v["status"] == "unusable":
            lines.append(f"{kind:<10} no       {v['why']}")
        else:
            seen = f"{v['g_per_U']} g per U so far, " if v["g_per_U"] else ""
            lines.append(f"{kind:<10} not yet  {seen}{v['why']}")
    split = {k: v for k, v in result["groups"].items() if v.get("derived_from")}
    if split:
        lines.append(f"{'':<10} split    the same lunch, by whether the day had already started "
                     "(a comparison, not a dose):")
        for kind, v in split.items():
            value = f"{v['g_per_U']} g per U" if v["g_per_U"] else "no usable fit"
            lines.append(f"{'':<10}          {kind:<24} {value}"
                         + (f", ISF {v['ISF_mgdl_per_U']}" if v.get("ISF_mgdl_per_U") else "")
                         + f", {v['meals']} meals"
                         + (f", error {v['noise'] * 100:.0f}%" if v.get("noise") else ""))
        pair = [v["g_per_U"] for v in split.values()]
        worst = max((v["noise"] for v in split.values() if v.get("noise")), default=None)
        if all(pair) and worst:
            gap = abs(pair[0] - pair[1]) / min(pair)
            lines.append(f"{'':<10}          a gap of {gap * 100:.0f}% against an error of "
                         f"{worst * 100:.0f}%: "
                         + ("worth telling apart" if gap > worst else
                            "inside the noise, so the split buys nothing yet"))
    for kind, v in result["groups"].items():
        m = v.get("moving")
        if m and m.get("known"):
            lines.append(f"{'':<10} {'moving ' if m['moved'] else 'steady '} {kind}: {m['why']}")
    for kind, v in result["groups"].items():
        r = v.get("recovery")
        if not r:
            continue
        seen = (f"the quickest seen was {r['fastest_h']} h" if r["fastest_h"]
                else "none was seen all the way back")
        lines.append(f"{'':<10} back     {kind}: peak at {r['peak_h']} h, "
                     f"{r['fast_back']} of {r['fast_of']} back within 2 h, {seen} "
                     f"({r['returned']} of {r['watched']} timed to the end, the rest ran into "
                     f"the next meal)")
    ready = result.get("ready", {})
    lines.append(f"In use: {', '.join(f'{k} {v} g/U' for k, v in ready.items())}"
                 if ready else "In use: the overall ratio for every meal, none is ready yet.")
    hist = result.get("history") or []
    if hist:
        lines.append(f"Kept from earlier runs: {len(hist)} (nothing here is final — every run "
                     "replaces the value and files the old one).")
    lines.append("Numbers this log supports, for a diabetologist to look at. Never a dose.")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default=EVENTS)
    p.add_argument("--libre-csv")
    p.add_argument("--cache", default=CACHE)
    p.add_argument("--window", type=float, default=WINDOW_H)
    p.add_argument("--recent-days", type=float, default=RECENT_DAYS,
                   help="only meals this recent are fitted; older ones are left out")
    p.add_argument("--force", action="store_true", help="refit even if the cache is current")
    p.add_argument("--json", action="store_true", help="print the raw result instead")
    args = p.parse_args()

    if args.json:
        # The readers print what they found as they go, which would land in front of the JSON and
        # make it unparsable. Their chatter goes to stderr so the output stays machine-readable.
        import contextlib
        import sys
        with contextlib.redirect_stdout(sys.stderr):
            result = calibrate(args.events, args.libre_csv, args.cache, args.force,
                               args.window, args.recent_days)
        print(json.dumps(result, indent=1))
        return

    result = calibrate(args.events, args.libre_csv, args.cache, args.force,
                       args.window, args.recent_days)
    for line in report(result):
        print(line)


if __name__ == "__main__":
    main()
