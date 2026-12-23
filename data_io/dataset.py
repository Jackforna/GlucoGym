"""
Real data for training: event log + Libre sensor -> 5-minute table.

EVENT LOG FORMAT (data/events.csv): one event per row, in time order.
    timestamp      "YYYY-MM-DD HH:MM", local time
    type           meal | bolus | sugar | basal | activity | note
    meal_id        links boluses and meals (e.g. "2026-11-18_lunch"): a bolus with the same id
                   is the pre-bolus or post-bolus of that meal
    name           breakfast, lunch, dinner, snack... for meals; prebolus, postbolus, correction for boluses;
                   "complete day" for the note that marks a day with every event logged
    carbs_g, sugars_g, protein_g, fat_g, fiber_g    meals and sugar only
    insulin_U      boluses (and basal) only
    insulin_type   rapid | long
    glucose_mgdl   value read at that moment, if noted (optional: the real one comes from the sensor)
    source         manual | estimate (e.g. average nutrition values to be checked)
    notes          free text
Older logs with Italian column names and values are converted automatically when loaded.

The log only contains raw data: everything that depends on the model (curves, IOB, COB...) is
computed here, so changing the simulator parameters never requires touching the data.

Usage:
    python dataset.py                         (reads data/glucose_storic.csv and data/events.csv)
    python dataset.py data/my_libre_export.csv --events data/events.csv --out data/dataset_5min.csv

The output dataset has one row every 5 minutes with:
    - the state, computed as the agent observes it in env.py (sensor, trend, IOB, COB, time...)
    - the actual actions (insulin, sugar) and the meals in that step
    - glucose after 30, 60 and 120 minutes (prediction targets)
    - "logged": True only on days with a filled-in log. On other days insulin and meals are unknown,
      so those rows must be excluded from training on actions and meals.
    - "complete_day": True only on days marked as complete (every meal, bolus and correction logged):
      the safest rows for training a dynamics model.
"""

import argparse

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import DT, Gluco_env, absorbed_fraction, insulin_on_board
from data_io.load_libre import GLUCOSE_FILE, load_libre

MACRO = ["carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g"]
EVENT_TYPES = {"meal", "bolus", "sugar", "basal", "activity", "note"}

# Older logs written in Italian: column names and values renamed when the file is loaded
OLD_COLUMNS = {
    "tipo": "type", "id_pasto": "meal_id", "nome": "name",
    "carboidrati_g": "carbs_g", "zuccheri_g": "sugars_g", "proteine_g": "protein_g",
    "grassi_g": "fat_g", "fibre_g": "fiber_g", "insulina_U": "insulin_U",
    "insulina_tipo": "insulin_type", "glicemia_mgdl": "glucose_mgdl", "fonte": "source", "note": "notes",
}
OLD_VALUES = {
    "type": {"pasto": "meal", "bolo": "bolus", "zucchero": "sugar", "basale": "basal",
             "attivita": "activity", "nota": "note"},
    "name": {"colazione": "breakfast", "pranzo": "lunch", "cena": "dinner", "merenda": "snack",
             "spuntino": "snack", "prebolo": "prebolus", "postbolo": "postbolus", "correzione": "correction",
             "bolo pasto": "meal bolus", "bolo": "bolus", "correzione ipoglicemia": "hypo treatment",
             "giornata completa": "complete day"},
    "insulin_type": {"rapida": "rapid", "lenta": "long"},
    "source": {"manuale": "manual", "stima": "estimate"},
}


def load_events(path="data/events.csv"):
    ev = pd.read_csv(path).rename(columns=OLD_COLUMNS)
    for col, mapping in OLD_VALUES.items():
        if col in ev:
            ev[col] = ev[col].replace(mapping)
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], format="%Y-%m-%d %H:%M")
    for c in MACRO + ["insulin_U", "glucose_mgdl"]:
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    unknown = set(ev["type"]) - EVENT_TYPES
    if unknown:
        raise ValueError(f"Unknown event types: {unknown}")
    return ev.sort_values("timestamp").reset_index(drop=True)


def meals_table(ev):
    # One meal per row, with its boluses linked through meal_id (pre-bolus and post-bolus)
    rows = []
    for _, m in ev[ev["type"] == "meal"].iterrows():
        boluses = ev[(ev["type"] == "bolus") & (ev["meal_id"] == m["meal_id"])]
        pre = boluses[boluses["timestamp"] <= m["timestamp"] + pd.Timedelta(minutes=30)]
        post = boluses[boluses["timestamp"] > m["timestamp"] + pd.Timedelta(minutes=30)]
        glucose = boluses["glucose_mgdl"].dropna()
        rows.append({
            "meal_id": m["meal_id"], "date": m["timestamp"].strftime("%Y-%m-%d"),
            "time": m["timestamp"].strftime("%H:%M"), "meal": m["name"],
            "glucose_before_mgdl": glucose.iloc[0] if len(glucose) else np.nan,
            "insulin_U": pre["insulin_U"].sum(),
            "prebolus_min": (m["timestamp"] - pre["timestamp"].min()).total_seconds() / 60 if len(pre) else np.nan,
            "postbolus_U": post["insulin_U"].sum() if len(post) else np.nan,
            "postbolus_after_min": (post["timestamp"].min() - m["timestamp"]).total_seconds() / 60 if len(post) else np.nan,
            **{c: m[c] for c in MACRO},
            "source": m["source"], "notes": m["notes"],
        })
    t = pd.DataFrame(rows)
    t["kcal"] = (4 * t["carbs_g"] + 4 * t["protein_g"] + 9 * t["fat_g"]).round(0)
    t["FPU"] = ((4 * t["protein_g"] + 9 * t["fat_g"]) / 100).round(2)
    t["carbs_per_U"] = (t["carbs_g"] / t["insulin_U"].replace(0, np.nan)).round(1)
    return t


def build_dataset(glucose, ev, env=None, max_gap_min=15):
    # glucose: Series of sensor glucose (time index), from load_libre
    env = env or Gluco_env()
    start = min(glucose.index.min(), ev["timestamp"].min()).floor(f"{DT}min")
    end = max(glucose.index.max(), ev["timestamp"].max()).ceil(f"{DT}min")
    grid = pd.date_range(start, end, freq=f"{DT}min")

    # Sensor on the 5-minute grid; short gaps interpolated, long ones left empty
    cgm = glucose.groupby(glucose.index.round(f"{DT}min")).mean().reindex(grid)
    cgm = cgm.interpolate(limit=max_gap_min // DT, limit_area="inside")

    df = pd.DataFrame(index=grid)
    df.index.name = "timestamp"
    df["cgm"] = cgm
    df["cgm_valid"] = df["cgm"].notna()
    df["trend_mgdl_h"] = (df["cgm"] - df["cgm"].shift(3)) * 4          # last 15 minutes, as in env.py
    hour = df.index.hour + df.index.minute / 60
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)

    # Actions and events in the step where they happen
    step = ev["timestamp"].dt.floor(f"{DT}min")
    is_ = lambda t: ev["type"] == t
    df["rapid_insulin_U"] = ev[is_("bolus")].groupby(step[is_("bolus")])["insulin_U"].sum().reindex(grid).fillna(0)
    df["long_insulin_U"] = ev[is_("basal")].groupby(step[is_("basal")])["insulin_U"].sum().reindex(grid).fillna(0)
    df["sugar_g"] = ev[is_("sugar")].groupby(step[is_("sugar")])["carbs_g"].sum().reindex(grid).fillna(0)
    for c in MACRO:
        df[f"meal_{c}"] = ev[is_("meal")].groupby(step[is_("meal")])[c].sum().reindex(grid).fillna(0)

    # State computed with the same model as the simulator
    minutes = (df.index - df.index[0]).total_seconds().values / 60
    boluses = [((t - df.index[0]).total_seconds() / 60, u) for t, u in
               zip(ev.loc[is_("bolus"), "timestamp"], ev.loc[is_("bolus"), "insulin_U"])]
    df["iob_U"] = sum(u * np.where(minutes >= t0, insulin_on_board(minutes - t0, env.insulin_peak), 0.0)
                      for t0, u in boluses) if boluses else 0.0
    cob = np.zeros(len(df)); fpu = np.zeros(len(df))
    for _, m in ev[is_("meal") | is_("sugar")].iterrows():
        t0 = (m["timestamp"] - df.index[0]).total_seconds() / 60
        if m["type"] == "sugar":
            parts = [("sugar", m["carbs_g"], env.theta_rescue, "carbs")]
        else:
            parts = env.meal_components(*(np.nan_to_num(m[c]) for c in MACRO))
        for _, grams, theta, kind in parts:
            left = np.array([grams * (1 - absorbed_fraction(t - t0, theta)) if t >= t0 else 0.0 for t in minutes])
            if kind == "fpu":
                fpu += left
            else:
                cob += left
    df["cob_g"], df["fpu_pending_g"] = cob, fpu
    last_bolus = pd.Series(np.where(df["rapid_insulin_U"] > 0, minutes, np.nan), index=df.index).ffill()
    df["min_since_last_bolus"] = np.minimum(minutes - last_bolus.values, 240)
    df.loc[last_bolus.isna().values, "min_since_last_bolus"] = 240

    # Targets: future glucose (for prediction and dynamics models)
    for h in (30, 60, 120):
        df[f"cgm_in_{h}min"] = df["cgm"].shift(-h // DT)

    # Days with a filled-in log: only there actions and meals are known
    logged_days = set(ev.loc[ev["type"].isin(["meal", "bolus"]), "timestamp"].dt.normalize())
    complete_days = set(ev.loc[(ev["type"] == "note") & (ev["name"] == "complete day"), "timestamp"].dt.normalize())
    df["logged"] = df.index.normalize().isin(logged_days)
    df["complete_day"] = df.index.normalize().isin(complete_days)
    df["day"] = df.index.strftime("%Y-%m-%d")
    return df.reset_index()


def main():
    parser = argparse.ArgumentParser(description="Builds the 5-minute dataset from the event log and the Libre")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE, help=f"CSV file exported from LibreView (default {GLUCOSE_FILE})")
    parser.add_argument("--events", default="data/events.csv", help="event log")
    parser.add_argument("--out", default="data/dataset_5min.csv", help="output dataset file")
    parser.add_argument("--logged-only", action="store_true", help="keep only the days with a filled-in log")
    args = parser.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    df = build_dataset(glucose, ev)
    if args.logged_only:
        df = df[df["logged"]]
    df.to_csv(args.out, index=False, float_format="%.3f")

    logged = df[df["logged"]]
    print(f"Dataset: {len(df)} 5-minute rows ({len(df) / 288:.1f} days), saved in {args.out}")
    print(f"Days with a filled-in log: {logged['day'].nunique()} "
          f"({len(logged)} rows, valid sensor data in {100 * logged['cgm_valid'].mean() if len(logged) else 0:.0f}%)")
    print(f"Complete days: {df.loc[df['complete_day'], 'day'].nunique()}")
    print(f"Events: {int((ev['type'] == 'meal').sum())} meals, {int((ev['type'] == 'bolus').sum())} boluses")


if __name__ == "__main__":
    main()
