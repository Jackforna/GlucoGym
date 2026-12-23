"""
Hybrid model: the physiology of env.py is the backbone, the LSTM ensemble learns its error.

finetune.py trains the models to forecast glucose from scratch. With 14 logged days that does not
work: measured on real windows, 10 units of insulin change the forecast by 0.1 mg/dL, so an agent
trained inside that model would learn that insulin does nothing. The reason is in the data, not in
the training: a bolus is almost always followed by a meal, so after a bolus glucose usually rises,
and separating "insulin lowers" from "the meal raises" needs far more days than we have.

Here the problem is split in two:
    - the CAUSAL part is the physiology of env.py: insulin lowers glucose following the exponential
      curve, carbohydrates raise it following the gamma curves. Its two parameters, insulin
      sensitivity (ISF) and the effect per gram of carbohydrate (CR), are fitted to the real data by
      least squares, so they are this patient's own;
    - the LSTM learns only what the physiology gets WRONG: the night drift, the dawn phenomenon, the
      late peaks from fat and protein, the day-to-day changes in sensitivity. These are exactly the
      things env.py guesses with random numbers, and exactly the things a few weeks of data can show.

The environment then computes
        glucose(t+k) = glucose(t) + physiology(t,k) + correction(t,k)
so the agent always sees a correct response to insulin, and the patient-specific shape comes from
the data. The ensemble spread is calibrated on validation and is used as the MOPO penalty.

Usage:
    python finetune_residual.py
    python finetune_residual.py --val-days 3 --epochs 60 --out models/residual
    python finetune_residual.py --garmin --out models/residual_garmin

--garmin adds the watch inputs of load_garmin.py (training load, whether a session is going on,
sleep and its score, stress, Body Battery, resting heart rate, steps). Train both ways and compare
the "physiology + correction" line: if the error does not go down, the watch is not helping yet and
the plain model is the one to keep.
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from data_io.dataset import load_events
from glucogym.env import DT, Gluco_env, absorbed_fraction, insulin_on_board
from training.finetune import EVENT_FEATURES, event_table, finetune_one, from_pretrained, row
from data_io.load_garmin import GARMIN_DIR, GARMIN_FEATURES, garmin_features
from data_io.load_libre import GLUCOSE_FILE, load_libre
from training.pretrain import FEATURES as SENSOR_FEATURES, GlucoseLSTM, HISTORY_H, HORIZON_H, REPORT_MIN, SCALE, errors, predict

HISTORY_STEPS = HISTORY_H * 60 // DT
HORIZON_STEPS = HORIZON_H * 60 // DT
FEATURE_COLS = SENSOR_FEATURES + list(EVENT_FEATURES)
EVENT_SCALES = np.array(list(EVENT_FEATURES.values()), dtype=np.float32)

# Sensible range for the fitted parameters: outside it the fit is not believable
ISF_BOUNDS = (20.0, 70.0)       # mg/dL per unit of rapid-acting insulin
CR_BOUNDS = (1.0, 4.0)          # mg/dL per gram of carbohydrate


def physiology_terms(df, ev, env, horizon=HORIZON_STEPS, keep_kinds=("carbs", "fpu")):
    """
    How much the physiology of env.py expects glucose to change over the next `horizon` steps,
    using ONLY the events that already happened (an agent cannot know the future ones).

    Returns two arrays of shape (rows, horizon), one per parameter:
        carb_term[i, k-1]     grams absorbed between step i and step i+k      -> multiply by CR
        insulin_term[i, k-1]  units that act between step i and step i+k      -> multiply by ISF
    so that  physiology(i, k) = CR * carb_term - ISF * insulin_term.
    Keeping the two apart makes it possible to fit CR and ISF by least squares.

    `keep_kinds` chooses which components of a meal go into the carbohydrate term. By default both,
    which is what the simulator models: meal_components returns the sugars and the complex carbs as
    'carbs' and the fat-and-protein share, converted to its carbohydrate equivalent, as 'fpu'. The
    units of CR follow that choice, and so do the units of ISF/CR. With both kinds it is grams of
    carbohydrate EQUIVALENT per unit, not grams of carbohydrate: a dinner of 78 g with 6.8 FPU
    counts as 105 g. Anything that multiplies a meal's dietary carbohydrates by that ratio is
    mixing two different quantities, and the error grows with the fat and protein of the meal.
    Pass ("carbs",) to fit a ratio in grams of dietary carbohydrate, which is what a bolus
    calculator that handles fat and protein separately actually needs.
    """
    n = len(df)
    t0 = df.index[0]
    pad = n + horizon + 1
    offsets = np.arange(pad) * DT          # minutes of each row of the padded grid

    carb_term = np.zeros((n, horizon), dtype=np.float32)
    insulin_term = np.zeros((n, horizon), dtype=np.float32)

    def accumulate(curve, start_row, into, sign):
        # curve[j]: value of the event at padded row j (0 before it happens)
        rows = np.arange(n)
        active = rows >= start_row          # the event is in the past only from its own row on
        for k in range(1, horizon + 1):
            into[active, k - 1] += sign * (curve[rows[active] + k] - curve[rows[active]])

    boluses = ev[ev["type"] == "bolus"]
    for _, b in boluses.iterrows():
        start = int(round((b["timestamp"] - t0).total_seconds() / 60 / DT))
        if not 0 <= start < n or not np.isfinite(b["insulin_U"]):
            continue
        age = offsets - start * DT
        # Units still to act: what disappears between i and i+k is what acted in between
        curve = np.where(age >= 0, b["insulin_U"] * insulin_on_board(np.maximum(age, 0), env.insulin_peak,
                                                                      env.insulin_duration), 0.0)
        accumulate(curve, start, insulin_term, -1.0)   # insulin_term = iob(i) - iob(i+k)

    macro = ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")
    for _, m in ev[ev["type"].isin(["meal", "sugar"])].iterrows():
        start = int(round((m["timestamp"] - t0).total_seconds() / 60 / DT))
        if not 0 <= start < n:
            continue
        if m["type"] == "sugar":
            parts = [("sugar", float(np.nan_to_num(m["carbs_g"])), env.theta_rescue, "carbs")]
        else:
            parts = env.meal_components(*(float(np.nan_to_num(m[c])) for c in macro))
        age = offsets - start * DT
        for _, grams, theta, kind in parts:
            if grams <= 0 or kind not in keep_kinds:
                continue
            absorbed = np.array([absorbed_fraction(a, theta) if a >= 0 else 0.0 for a in age])
            accumulate(grams * absorbed, start, carb_term, +1.0)

    return carb_term, insulin_term


def make_windows(df, carb_term, insulin_term, cr, isf, extra=EVENT_FEATURES):
    """
    Windows with the residual as target: real change minus the change the physiology expects.

    `extra` is the non-sensor part of the input, as {column: scale}: the events alone by default,
    events plus the Garmin columns with --garmin.
    """
    sensor = df[SENSOR_FEATURES].to_numpy(dtype=np.float32)
    events = np.stack([df[c].to_numpy(dtype=np.float32) / s for c, s in extra.items()], axis=1)
    phys = cr * carb_term - isf * insulin_term                       # (rows, horizon), mg/dL

    ok_step = np.isfinite(sensor).all(axis=1) & np.isfinite(events).all(axis=1) & df["usable"].to_numpy()
    bad = np.concatenate([[0], np.cumsum(~ok_step)])
    total = HISTORY_STEPS + HORIZON_STEPS
    starts = np.arange(0, len(df) - total + 1)
    starts = starts[bad[starts + total] - bad[starts] == 0]

    idx = starts[:, None] + np.arange(total)[None, :]
    x_sensor = sensor[idx[:, :HISTORY_STEPS]].copy()
    last_row = starts + HISTORY_STEPS - 1                            # the step the forecast starts from
    last = x_sensor[:, -1, 0].copy()
    real_change = sensor[idx[:, HISTORY_STEPS:], 0] - last[:, None]
    y = (real_change - phys[last_row]) / SCALE                       # what the physiology does not explain
    x_sensor[:, :, 0] = (x_sensor[:, :, 0] - 120) / SCALE
    x_sensor[:, :, 1] = x_sensor[:, :, 1] / 10
    x = np.concatenate([x_sensor, events[idx[:, :HISTORY_STEPS]]], axis=2)
    return (x.astype(np.float32), y.astype(np.float32), real_change.astype(np.float32),
            phys[last_row].astype(np.float32), df.index[last_row])


def fit_parameters(df, carb_term, insulin_term):
    """
    Fits CR and ISF to the data by least squares: the real change is explained with
    CR * carbs_absorbed - ISF * insulin_acted, and the rest is left to the LSTM.
    Uses every usable step and every horizon, so the fit is on the whole forecast window.
    """
    cgm = df["cgm"].to_numpy(dtype=np.float32)
    rows = np.arange(len(df) - HORIZON_STEPS)
    usable = df["usable"].to_numpy()[: len(rows)] & np.isfinite(cgm[: len(rows)])
    rows = rows[usable]
    change, a_carb, a_ins = [], [], []
    for k in range(1, HORIZON_STEPS + 1):
        future = cgm[rows + k]
        ok = np.isfinite(future)
        change.append(future[ok] - cgm[rows][ok])
        a_carb.append(carb_term[rows[ok], k - 1])
        a_ins.append(-insulin_term[rows[ok], k - 1])
    b = np.concatenate(change)
    A = np.stack([np.concatenate(a_carb), np.concatenate(a_ins)], axis=1)
    (cr, isf), *_ = np.linalg.lstsq(A, b, rcond=None)
    cr_used = float(np.clip(cr, *CR_BOUNDS))
    isf_used = float(np.clip(isf, *ISF_BOUNDS))
    return (float(cr), float(isf)), (cr_used, isf_used), len(b)


def check_against_env(env, ev, df, carb_term, insulin_term, cr, isf, when=None):
    """
    Safety check: the same quantity computed the way model_env.py does it, step by step from the
    active boluses and carbohydrates. If the two disagree the environment and the training would
    be using different physiology, which is the one mistake that would be invisible later.
    """
    rows = np.flatnonzero(df["usable"].to_numpy()[:-HORIZON_STEPS])
    if len(rows) == 0:
        return None
    i = int(rows[len(rows) // 2]) if when is None else when
    t = df.index[i]
    boluses, carbs = [], []
    for _, e in ev[(ev["timestamp"] <= t) & (ev["timestamp"] > t - pd.Timedelta(hours=24))].iterrows():
        age = (t - e["timestamp"]).total_seconds() / 60.0
        if e["type"] == "bolus" and np.isfinite(e["insulin_U"]):
            boluses.append((float(e["insulin_U"]), age))
        elif e["type"] == "sugar":
            carbs.append((float(np.nan_to_num(e["carbs_g"])), env.theta_rescue, age))
        elif e["type"] == "meal":
            macro = [float(np.nan_to_num(e[c])) for c in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")]
            for _, grams, theta, _ in env.meal_components(*macro):
                carbs.append((grams, theta, age))
    total, step_by_step = 0.0, []
    for _ in range(HORIZON_STEPS):
        drop = sum(u * (insulin_on_board(a, env.insulin_peak, env.insulin_duration)
                        - insulin_on_board(a + DT, env.insulin_peak, env.insulin_duration))
                   for u, a in boluses) * isf
        rise = sum(g * cr * (absorbed_fraction(a + DT, th) - absorbed_fraction(a, th)) for g, th, a in carbs)
        total += rise - drop
        step_by_step.append(total)
        boluses = [(u, a + DT) for u, a in boluses]
        carbs = [(g, th, a + DT) for g, th, a in carbs]
    expected = cr * carb_term[i] - isf * insulin_term[i]
    return float(np.abs(np.array(step_by_step) - expected).max())


def main():
    parser = argparse.ArgumentParser(description="Trains the ensemble on the error of the physiology of env.py.")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE, help=f"LibreView export (default {GLUCOSE_FILE})")
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--pretrained", default="models/pretrain", help="folder written by pretrain.py")
    parser.add_argument("--out", default="models/residual")
    parser.add_argument("--val-days", type=int, default=3, help="last complete days kept for validation")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--isf", type=float, help="insulin sensitivity: by default fitted to the data")
    parser.add_argument("--cr", type=float, help="mg/dL per gram of carbohydrate: by default fitted to the data")
    parser.add_argument("--garmin", action="store_true",
                        help="add the watch inputs (training, sleep, stress, resting heart rate, steps)")
    parser.add_argument("--garmin-folder", default=GARMIN_DIR)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pre_dir = Path(args.pretrained)
    pre_config = json.loads((pre_dir / "config.json").read_text())
    if pre_config["features"] != SENSOR_FEATURES or pre_config["history_h"] != HISTORY_H:
        raise SystemExit("The pre-trained models were made with other settings: run pretrain.py again.")

    env = Gluco_env()
    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    df, complete = event_table(glucose, ev)

    # Watch inputs. They are added to the input rows exactly like the event columns, so the models
    # see them along with insulin and meals: the physiology already explains the bolus and the
    # carbohydrates, which leaves the LSTM free to use training and sleep to explain what is left,
    # the day-to-day change in sensitivity that env.py otherwise invents with a random number.
    extra = dict(EVENT_FEATURES)
    garmin_defaults = {}
    if args.garmin:
        gf = garmin_features(df.index, args.garmin_folder)
        for c in GARMIN_FEATURES:
            df[c] = gf[c].to_numpy(dtype=np.float32)
        extra.update(GARMIN_FEATURES)
        usable = df["usable"].to_numpy()
        garmin_defaults = {c: float(np.nanmedian(df.loc[usable, c])) for c in GARMIN_FEATURES}
        covered = 100 * float((gf.loc[usable, "sleep_h"] > 0).mean()) if usable.any() else 0.0
        print(f"Garmin: {len(GARMIN_FEATURES)} extra inputs from {args.garmin_folder}/, "
              f"sleep known on {covered:.0f}% of the usable steps")
        if covered < 50:
            print("  Warning: the export covers less than half of the logged days, so these "
                  "inputs are mostly filled with the median and can add little.")

    carb_term, insulin_term = physiology_terms(df, ev, env)

    fitted, (cr, isf), n_points = fit_parameters(df, carb_term, insulin_term)
    ratio = f", {fitted[1] / fitted[0]:.0f} g per U" if fitted[0] > 0 else ""
    print(f"Physiology fitted on {n_points} points: ISF {fitted[1]:.1f} mg/dL per U, "
          f"{fitted[0]:.2f} mg/dL per g of carbohydrate{ratio}")
    if args.isf is not None:
        isf = args.isf
    if args.cr is not None:
        cr = args.cr
    if (cr, isf) != fitted:
        print(f"Values used: ISF {isf:.1f} mg/dL per U, {cr:.2f} mg/dL per g ({isf / cr:.0f} g per U)")

    err = check_against_env(env, ev, df, carb_term, insulin_term, cr, isf)
    if err is not None:
        print(f"Check against the step-by-step physiology of the environment: largest difference {err:.3f} mg/dL")
        if err > 1.0:
            raise SystemExit("The training and the environment do not agree on the physiology: stop here.")

    x, y, real_change, phys, times = make_windows(df, carb_term, insulin_term, cr, isf, extra)
    print(f"Complete days: {len(complete)}, windows: {len(x)}")

    # Complete days whose sensor data is already in the export: a day logged after the last
    # LibreView download has events but no glucose, so it cannot be used yet
    with_data = {t.normalize() for t in times}
    usable_days = [d for d in complete if d in with_data]
    if len(usable_days) < len(complete):
        print(f"Note: {len(complete) - len(usable_days)} complete days have no sensor data yet "
              f"(download a new CSV from LibreView); {len(usable_days)} days usable")
    if len(usable_days) <= args.val_days:
        raise SystemExit("Not enough complete days with sensor data: download a new export from LibreView.")
    val_start = usable_days[-args.val_days]
    va = np.asarray(times >= val_start)
    tr = np.asarray(times < val_start - pd.Timedelta(hours=HORIZON_H))
    if tr.sum() < 100 or va.sum() < 20:
        raise SystemExit(f"Too few windows (training {tr.sum()}, validation {va.sum()}): log more complete days.")
    print(f"Training: {tr.sum()} windows ({len(complete) - args.val_days} days), "
          f"validation: {va.sum()} windows (from {val_start:%Y-%m-%d})")

    n_extra = len(extra)
    models = []
    for seed in range(pre_config["seeds"]):
        state = torch.load(pre_dir / f"lstm_seed{seed}.pt", map_location="cpu")
        print(f"Model {seed + 1}/{pre_config['seeds']}")
        torch.manual_seed(seed)
        models.append(finetune_one(from_pretrained(state, n_extra), x[tr], y[tr], x[va], y[va],
                                   args.epochs, args.batch, args.lr, device))

    # Comparison on validation, all in mg/dL on the real glucose change
    target = real_change[va] / SCALE                                  # what actually happened
    phys_only = phys[va] / SCALE                                      # physiology alone
    preds = predict(models, x[va], device)                            # the residual, per model
    hybrid = phys_only + preds.mean(axis=0)                           # physiology + correction
    pre_models = []
    for seed in range(pre_config["seeds"]):
        m = GlucoseLSTM().to(device)
        m.load_state_dict(torch.load(pre_dir / f"lstm_seed{seed}.pt", map_location="cpu"))
        pre_models.append(m)
    sensor_only = predict(pre_models, x[va][:, :, :len(SENSOR_FEATURES)], device).mean(axis=0)

    baseline = errors(np.zeros_like(target), target)
    phys_err = errors(phys_only, target)
    sensor_err = errors(sensor_only, target)
    hybrid_err = errors(hybrid, target)
    print("\nValidation error (mg/dL)            " + "".join(f"{m:>16} min" for m in REPORT_MIN))
    print(row("no change (last value)", baseline))
    print(row("physiology only", phys_err))
    print(row("pre-trained (sensor only)", sensor_err))
    print(row("physiology + correction", hybrid_err))

    spread = preds.std(axis=0)
    rmse = np.sqrt(np.mean((hybrid - target) ** 2, axis=0))
    spread_scale = (rmse / np.maximum(spread.mean(axis=0), 1e-6)).tolist()
    print("  spread scale (error / spread)     " + "".join(f"  {spread_scale[m // DT - 1]:21.1f}" for m in REPORT_MIN))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(models):
        torch.save(m.state_dict(), out / f"lstm_seed{i}.pt")
    config = {**pre_config, "model": "residual", "features": SENSOR_FEATURES + list(extra),
              "event_scales": extra, "garmin": bool(args.garmin), "garmin_defaults": garmin_defaults,
              "ISF": isf, "CR_factor": cr,
              "ISF_fitted": fitted[1], "CR_fitted": fitted[0], "insulin_peak": env.insulin_peak,
              "complete_days": [str(d.date()) for d in complete],
              "validation_from": str(val_start.date()), "spread_scale": spread_scale,
              "validation": {"baseline": baseline, "physiology": phys_err,
                             "sensor_only": sensor_err, "hybrid": hybrid_err}}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"\nSaved {len(models)} models and config.json in {out}/")
    print("Use them with: python model_env.py --models " + str(out))
    if len(complete) < 28:
        print(f"Note: {len(complete)} complete days only. The numbers are indicative until about 28.")


if __name__ == "__main__":
    main()
