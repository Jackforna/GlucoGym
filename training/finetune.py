"""
Fine-tuning of the pre-trained glucose LSTMs on the days with a complete event log.

The pre-trained models (pretrain.py) only know the sensor curve. Here they also get what was
logged in data/events.csv: boluses, basal, sugar, meals, and the curves computed from them
with the same model as env.py (insulin on board, carbohydrates on board, pending fat-protein units).
The new inputs start with zero weights, so at the start each model forecasts exactly like its
pre-trained version and only learns from the logged events what they add.

Training uses only the windows inside complete days (note "complete day" in the log).
A complete day also covers the night after it, until NIGHT_END_H of the next morning,
because the night corrections are part of the day they follow.
The hours after a "dose issue" note (insulin dose not fully delivered or absorbed) are left out:
there the logged insulin is not the insulin that acted, and the model would learn a wrong effect.

The last days are kept for validation, and the result is compared with:
    - "no change": glucose stays at the last value
    - the pre-trained models, which do not see the events
The ensemble spread is also calibrated: on validation it is rescaled to match the real error,
so that it can be used as uncertainty (MOPO penalty for the agent).

Usage:
    python finetune.py
    python finetune.py --val-days 3 --epochs 60 --pretrained models/pretrain --out models/finetune
"""

# On Windows torch must be imported before numpy and pandas: their bundled C++ runtime DLLs,
# loaded first, can be older than the one torch needs (error WinError 1114 on c10.dll)
import torch
from torch import nn

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from data_io.dataset import build_dataset, load_events
from glucogym.env import DT
from data_io.load_libre import GLUCOSE_FILE, load_libre
from training.pretrain import FEATURES as SENSOR_FEATURES, GlucoseLSTM, HISTORY_H, HORIZON_H, REPORT_MIN, SCALE, errors, predict

NIGHT_END_H = 8             # a complete day includes the night after it, until 8:00
ILLNESS_HOURS = 10          # an "illness" note covers the following hours
DOSE_ISSUE_HOURS = 6        # a "dose issue" note excludes the following hours (insulin duration in env.py)

# Event inputs and the scale that brings them to values around 0-1
EVENT_FEATURES = {
    "rapid_insulin_U": 5.0,     # bolus in this step
    "long_insulin_U": 15.0,     # basal in this step
    "sugar_g": 20.0,            # sugar or hypo treatment in this step
    "meal_carbs_g": 50.0,       # meal in this step
    "meal_protein_g": 50.0,
    "meal_fat_g": 50.0,
    "iob_U": 5.0,               # insulin on board (env.py curve)
    "cob_g": 50.0,              # carbohydrates on board
    "fpu_pending_g": 50.0,      # fat-protein units still to act, as carbohydrate equivalent
    "illness": 1.0,             # 1 during the hours after an "illness" note
}


def event_table(glucose, ev):
    """5-minute table with sensor and event inputs, and the rows usable for training."""
    complete = sorted(ev.loc[(ev["type"] == "note") & (ev["name"] == "complete day"), "timestamp"].dt.normalize().unique())
    if not complete:
        raise SystemExit("No complete days in the event log.")
    # Only the period around the logged days: the rest of the sensor history is not needed here
    start, end = complete[0] - pd.Timedelta(days=1), complete[-1] + pd.Timedelta(days=2)
    df = build_dataset(glucose[(glucose.index >= start) & (glucose.index < end)], ev).set_index("timestamp")
    df = df[(df.index >= start) & (df.index < end)]

    # Sensor inputs, computed as in pretrain.py
    df["delta"] = df["cgm"].diff()

    # Illness notes: flag on for the following hours
    df["illness"] = 0.0
    for t in ev.loc[(ev["type"] == "note") & (ev["name"] == "illness"), "timestamp"]:
        df.loc[(df.index >= t) & (df.index < t + pd.Timedelta(hours=ILLNESS_HOURS)), "illness"] = 1.0

    # Usable rows: complete day, or the night after a complete day
    day = df.index.normalize()
    usable = day.isin(complete) | ((day - pd.Timedelta(days=1)).isin(complete) & (df.index.hour < NIGHT_END_H))
    # Dose issues: the logged dose did not act as logged, so these hours are not used.
    # A window is kept only if all its steps are usable, so every window that sees this period is dropped
    issues = ev.loc[(ev["type"] == "note") & (ev["name"] == "dose issue"), "timestamp"]
    for t in issues:
        usable &= ~((df.index >= t) & (df.index < t + pd.Timedelta(hours=DOSE_ISSUE_HOURS)))
    if len(issues):
        print(f"Dose issues: {len(issues)}, {DOSE_ISSUE_HOURS} h left out after each")
    df["usable"] = usable
    return df, complete


def make_windows(df, history=HISTORY_H * 60 // DT, horizon=HORIZON_H * 60 // DT):
    """Windows with complete sensor data and every step inside the usable period."""
    sensor = df[SENSOR_FEATURES].to_numpy(dtype=np.float32)
    events = np.stack([df[c].to_numpy(dtype=np.float32) / s for c, s in EVENT_FEATURES.items()], axis=1)
    ok_step = np.isfinite(sensor).all(axis=1) & np.isfinite(events).all(axis=1) & df["usable"].to_numpy()
    bad = np.concatenate([[0], np.cumsum(~ok_step)])
    total = history + horizon
    starts = np.arange(0, len(df) - total + 1)
    starts = starts[bad[starts + total] - bad[starts] == 0]

    idx = starts[:, None] + np.arange(total)[None, :]
    x_sensor = sensor[idx[:, :history]].copy()
    last = x_sensor[:, -1, 0].copy()
    y = (sensor[idx[:, history:], 0] - last[:, None]) / SCALE
    x_sensor[:, :, 0] = (x_sensor[:, :, 0] - 120) / SCALE
    x_sensor[:, :, 1] = x_sensor[:, :, 1] / 10
    x = np.concatenate([x_sensor, events[idx[:, :history]]], axis=2)
    times = df.index[starts + history - 1]
    return x.astype(np.float32), y.astype(np.float32), times


def from_pretrained(state, n_extra):
    """A model with more inputs: the pre-trained weights are copied, the new inputs start at zero."""
    model = GlucoseLSTM(n_features=len(SENSOR_FEATURES) + n_extra)
    own = model.state_dict()
    for k, v in state.items():
        if k == "lstm.weight_ih_l0":
            w = torch.zeros_like(own[k])
            w[:, :v.shape[1]] = v
            own[k] = w
        else:
            own[k] = v
    model.load_state_dict(own)
    return model


def finetune_one(model, x_tr, y_tr, x_va, y_va, epochs, batch, lr, device, patience=8):
    model = model.to(device)
    # Low learning rate and weight decay: few days of data, the model must not forget the pre-training
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    xt, yt = torch.tensor(x_tr), torch.tensor(y_tr)
    xv, yv = torch.tensor(x_va).to(device), torch.tensor(y_va).to(device)
    with torch.no_grad():
        model.eval()
        best = float(nn.functional.mse_loss(model(xv), yv))
    best_state, wait = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
    print(f"    before fine-tuning: validation {best:.4f}")
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            b = order[i:i + batch]
            loss = nn.functional.mse_loss(model(xt[b].to(device)), yt[b].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(nn.functional.mse_loss(model(xv), yv))
        print(f"    epoch {epoch + 1:2d}: train {loss.item():.4f}  validation {val:.4f}")
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"    no improvement for {patience} epochs, stop")
                break
    model.load_state_dict(best_state)
    return model


def row(label, e):
    return f"  {label:<34}" + "".join(f"  RMSE {e[m][0]:5.1f} MAE {e[m][1]:5.1f}" for m in REPORT_MIN)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the pre-trained LSTMs on the complete logged days.")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE, help=f"LibreView export (default {GLUCOSE_FILE})")
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--pretrained", default="models/pretrain", help="folder written by pretrain.py")
    parser.add_argument("--out", default="models/finetune")
    parser.add_argument("--val-days", type=int, default=3, help="last complete days kept for validation")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pre_dir = Path(args.pretrained)
    pre_config = json.loads((pre_dir / "config.json").read_text())
    if pre_config["features"] != SENSOR_FEATURES or pre_config["history_h"] != HISTORY_H:
        raise SystemExit("The pre-trained models were made with other settings: run pretrain.py again.")

    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    df, complete = event_table(glucose, ev)
    x, y, times = make_windows(df)
    print(f"Complete days: {len(complete)}, windows: {len(x)}")

    # Validation: the windows that end in the last complete days (with their nights)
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
    # Training windows must not overlap validation in their future part
    tr = np.asarray(times < val_start - pd.Timedelta(hours=HORIZON_H))
    if tr.sum() < 100 or va.sum() < 20:
        raise SystemExit(f"Too few windows (training {tr.sum()}, validation {va.sum()}): log more complete days.")
    print(f"Training: {tr.sum()} windows ({len(complete) - args.val_days} days), "
          f"validation: {va.sum()} windows (from {val_start:%Y-%m-%d})")

    n_extra = len(EVENT_FEATURES)
    pre_models, models = [], []
    for seed in range(pre_config["seeds"]):
        state = torch.load(pre_dir / f"lstm_seed{seed}.pt", map_location="cpu")
        pre = GlucoseLSTM().to(device)
        pre.load_state_dict(state)
        pre_models.append(pre)
        print(f"Model {seed + 1}/{pre_config['seeds']}")
        torch.manual_seed(seed)
        models.append(finetune_one(from_pretrained(state, n_extra), x[tr], y[tr], x[va], y[va],
                                   args.epochs, args.batch, args.lr, device))

    # Comparison on validation
    n_sensor = len(SENSOR_FEATURES)
    pre_mean = predict(pre_models, x[va][:, :, :n_sensor], device).mean(axis=0)
    preds = predict(models, x[va], device)
    mean = preds.mean(axis=0)
    baseline, pretrained, finetuned = errors(np.zeros_like(y[va]), y[va]), errors(pre_mean, y[va]), errors(mean, y[va])
    print("\nValidation error (mg/dL)            " + "".join(f"{m:>16} min" for m in REPORT_MIN))
    print(row("no change (last value)", baseline))
    print(row("pre-trained (sensor only)", pretrained))
    print(row("fine-tuned (sensor + events)", finetuned))

    # Spread calibration: scale so that, on validation, the spread matches the real error
    spread = preds.std(axis=0)
    rmse = np.sqrt(np.mean((mean - y[va]) ** 2, axis=0))
    spread_scale = (rmse / np.maximum(spread.mean(axis=0), 1e-6)).tolist()
    print("  spread scale (error / spread)     " + "".join(f"  {spread_scale[m // DT - 1]:21.1f}" for m in REPORT_MIN))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(models):
        torch.save(m.state_dict(), out / f"lstm_seed{i}.pt")
    config = {**pre_config, "features": SENSOR_FEATURES + list(EVENT_FEATURES),
              "event_scales": EVENT_FEATURES, "complete_days": [str(d.date()) for d in complete],
              "validation_from": str(val_start.date()), "spread_scale": spread_scale,
              "validation": {"baseline": baseline, "pretrained": pretrained, "finetuned": finetuned}}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"\nSaved {len(models)} models and config.json in {out}/")
    if len(complete) < 28:
        print(f"Note: {len(complete)} complete days only. The numbers are indicative until about 28.")


if __name__ == "__main__":
    main()
