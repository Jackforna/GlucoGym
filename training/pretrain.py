"""
Pre-training of the glucose forecasting LSTM on the Libre sensor history only.

On the days without a filled-in log, meals and insulin are unknown: the model only sees the
sensor curve and the time of day, and learns the "basic physiology" (night trend, dawn effect,
daily rhythm, how a rise or a fall usually goes on). The fine-tuning on the logged days
(meals, boluses, basal, sugar) starts from these weights.

Task: from the last HISTORY hours of sensor data, predict glucose for the next HORIZON hours
(one value every 5 minutes). The model predicts the change from the last reading.

An ensemble of models with different seeds is trained: where they disagree, the forecast is
uncertain (used later as the MOPO-style penalty for the agent).

Usage:
    python pretrain.py                        (reads data/glucose_storic.csv)
    python pretrain.py --seeds 5 --epochs 30 --out models/pretrain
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

from glucogym.env import DT
from data_io.load_libre import GLUCOSE_FILE, load_libre

HISTORY_H = 6               # hours of past sensor data given to the model
HORIZON_H = 2               # hours predicted
MAX_GAP_MIN = 15            # short sensor gaps are interpolated, longer ones break the windows
REPORT_MIN = (30, 60, 120)  # horizons shown in the results
FEATURES = ["cgm", "delta", "hour_sin", "hour_cos"]
SCALE = 100.0               # mg/dL -> model units


def sensor_grid(glucose, max_gap_min=MAX_GAP_MIN):
    """Sensor values on a regular 5-minute grid, with the inputs of the model."""
    grid = pd.date_range(glucose.index.min().floor(f"{DT}min"), glucose.index.max().ceil(f"{DT}min"),
                         freq=f"{DT}min")
    cgm = glucose.groupby(glucose.index.round(f"{DT}min")).mean().reindex(grid)
    cgm = cgm.interpolate(limit=max_gap_min // DT, limit_area="inside")
    df = pd.DataFrame(index=grid)
    df["cgm"] = cgm
    df["delta"] = cgm.diff()
    hour = grid.hour + grid.minute / 60
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    return df


def make_windows(df, history=HISTORY_H * 60 // DT, horizon=HORIZON_H * 60 // DT, stride=1):
    """All the windows with complete sensor data in the history and in the future part.
    Returns inputs (N, history, features), targets (N, horizon) as change from the last reading,
    last readings (N,) and the start time of each prediction (N,)."""
    values = df[FEATURES].to_numpy(dtype=np.float32)
    valid = np.isfinite(values).all(axis=1)
    # Number of invalid steps up to each position: a window is complete if this does not change
    bad = np.concatenate([[0], np.cumsum(~valid)])
    total = history + horizon
    starts = np.arange(0, len(df) - total + 1, stride)
    ok = bad[starts + total] - bad[starts] == 0
    starts = starts[ok]

    idx = starts[:, None] + np.arange(total)[None, :]
    block = values[idx]                                   # (N, total, features)
    x = block[:, :history].copy()
    last = x[:, -1, 0].copy()
    y = block[:, history:, 0] - last[:, None]             # future change, mg/dL
    # Inputs scaled to small numbers: glucose centered on 120, deltas in tens of mg/dL
    x[:, :, 0] = (x[:, :, 0] - 120) / SCALE
    x[:, :, 1] = x[:, :, 1] / 10
    times = df.index[starts + history - 1]
    return x, y / SCALE, last, times


class GlucoseLSTM(nn.Module):
    def __init__(self, n_features=len(FEATURES), horizon=HORIZON_H * 60 // DT, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def split_by_days(times, val_fraction):
    """The last days go to validation: the model is tested on a period it has never seen."""
    days = np.array(times.normalize().unique())
    cut = days[int(len(days) * (1 - val_fraction))]
    return np.asarray(times < cut), np.asarray(times >= cut + pd.Timedelta(hours=HORIZON_H + HISTORY_H))


def errors(pred_change, true_change):
    """RMSE and MAE in mg/dL at the report horizons."""
    out = {}
    for m in REPORT_MIN:
        k = m // DT - 1
        diff = (pred_change[:, k] - true_change[:, k]) * SCALE
        out[m] = (float(np.sqrt(np.mean(diff ** 2))), float(np.mean(np.abs(diff))))
    return out


def train_one(seed, x_tr, y_tr, x_va, y_va, epochs, batch, lr, device, patience=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GlucoseLSTM().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt, yt = torch.tensor(x_tr), torch.tensor(y_tr)
    xv, yv = torch.tensor(x_va).to(device), torch.tensor(y_va).to(device)
    best, best_state, wait = np.inf, None, 0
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
        print(f"  seed {seed} epoch {epoch + 1:2d}: train {loss.item():.4f}  validation {val:.4f}")
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"  seed {seed}: no improvement for {patience} epochs, stop")
                break
    model.load_state_dict(best_state)
    return model


def predict(models, x, device, batch=4096):
    """Forecasts of every model of the ensemble: (models, N, horizon)."""
    outs = []
    with torch.no_grad():
        for m in models:
            m.eval()
            outs.append(np.concatenate([m(torch.tensor(x[i:i + batch]).to(device)).cpu().numpy()
                                        for i in range(0, len(x), batch)]))
    return np.stack(outs)


def main():
    parser = argparse.ArgumentParser(description="Pre-train the glucose LSTM on the Libre sensor history.")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE, help=f"LibreView export (default {GLUCOSE_FILE})")
    parser.add_argument("--out", default="models/pretrain", help="folder for the trained models")
    parser.add_argument("--seeds", type=int, default=5, help="models in the ensemble")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--stride", type=int, default=1, help="steps between two windows (2-3 for a faster test)")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="last part of the days used for validation")
    parser.add_argument("--dayfirst", action="store_true", default=None, help="dates in the export are day/month")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    glucose, _ = load_libre(args.libre_csv, args.dayfirst)
    df = sensor_grid(glucose)
    x, y, last, times = make_windows(df, stride=args.stride)
    days = times.normalize().nunique()
    print(f"Sensor data: {glucose.index.min():%Y-%m-%d} -> {glucose.index.max():%Y-%m-%d}, "
          f"{days} days with complete windows, {len(x)} windows")
    if len(x) < 1000:
        raise SystemExit("Too little sensor data for training.")

    tr, va = split_by_days(times, args.val_fraction)
    print(f"Training: {tr.sum()} windows, validation: {va.sum()} windows (from {times[va][0]:%Y-%m-%d})")

    models = []
    for seed in range(args.seeds):
        print(f"Model {seed + 1}/{args.seeds}")
        models.append(train_one(seed, x[tr], y[tr], x[va], y[va], args.epochs, args.batch, args.lr, device))

    # Results on validation: single models, ensemble mean, and the "no change" forecast as baseline
    preds = predict(models, x[va], device)
    mean = preds.mean(axis=0)
    spread = preds.std(axis=0) * SCALE
    baseline = errors(np.zeros_like(y[va]), y[va])
    ensemble = errors(mean, y[va])
    print("\nValidation error (mg/dL)            " + "".join(f"{m:>16} min" for m in REPORT_MIN))
    print("  no change (last value)            " + "".join(f"  RMSE {baseline[m][0]:5.1f} MAE {baseline[m][1]:5.1f}" for m in REPORT_MIN))
    for i, p in enumerate(preds):
        e = errors(p, y[va])
        print(f"  model {i + 1}                           " + "".join(f"  RMSE {e[m][0]:5.1f} MAE {e[m][1]:5.1f}" for m in REPORT_MIN))
    print("  ensemble mean                     " + "".join(f"  RMSE {ensemble[m][0]:5.1f} MAE {ensemble[m][1]:5.1f}" for m in REPORT_MIN))
    print("  ensemble spread (mean std)        " + "".join(f"  {spread[:, m // DT - 1].mean():21.1f}" for m in REPORT_MIN))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(models):
        torch.save(m.state_dict(), out / f"lstm_seed{i}.pt")
    config = {"features": FEATURES, "history_h": HISTORY_H, "horizon_h": HORIZON_H, "dt_min": DT,
              "scale": SCALE, "seeds": args.seeds, "validation_from": str(times[va][0].date()),
              "validation": {"baseline": baseline, "ensemble": ensemble}}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"\nSaved {len(models)} models and config.json in {out}/")


if __name__ == "__main__":
    main()
