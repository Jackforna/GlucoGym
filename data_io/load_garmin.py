"""
Reads the Garmin Connect export and turns it into features aligned with the 5-minute grid.

env.py simulates what sleep, stress and exercise do to insulin sensitivity with a random number:
`daily_isf_sd`, which moves the sensitivity by about 10% a day with no reason behind it. These are
the real numbers behind that guess. Exercise is the strongest of the three: a weights session
raises insulin sensitivity for up to a day or two afterwards, which is exactly the kind of effect
the glucose model cannot learn from the diary alone.

WHERE THE DATA COMES FROM
Request the export at garmin.com, Account, Data Management, Export Your Data. A ZIP arrives by
email within a few days. Unzip it and copy these files into data/garmin/:
    DI_CONNECT/DI-Connect-Wellness/*_sleepData.json          sleep, one row per night
    DI_CONNECT/DI-Connect-Aggregator/UDSFile_*.json          one row per day: stress, Body Battery,
                                                             resting heart rate, steps, calories
    DI_CONNECT/DI-Connect-Fitness/*_summarizedActivities.json  one row per workout
The files come in blocks of 100 days, so there are several of each: they are all read and joined.

TWO TRAPS IN THE EXPORT, HANDLED HERE
    - in the activities, `calories` and `bmrCalories` are in KILOJOULES, not kilocalories. Dividing
      by 4.1868 makes the basal calories match the daily summary exactly, which is how we know.
    - `duration` is in milliseconds, and `startTimeLocal` is already shifted to local time, while
      `startTimeGmt` is not.

Usage:
    python load_garmin.py                     coverage and what the data says about the glucose
    python load_garmin.py --out data/garmin_daily.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GARMIN_DIR = "data/garmin"
KJ_PER_KCAL = 4.1868          # the activities store energy in kilojoules
TRAINING_TAU_H = 24.0         # exercise raises insulin sensitivity for about a day afterwards

# Features added to the 5-minute grid, and the scale that brings them to values around 0-1,
# in the same form as EVENT_FEATURES in finetune.py
GARMIN_FEATURES = {
    "training_load": 2.0,        # hours of training in the last day or two, with exponential decay
    "training_now": 1.0,         # 1 while a workout is going on
    "sleep_h": 8.0,              # hours slept the night before
    "sleep_quality": 100.0,      # Garmin sleep score of that night
    "stress_avg": 50.0,          # mean stress of the day
    "body_battery_low": 100.0,   # lowest Body Battery of the day
    "resting_hr": 60.0,          # resting heart rate of the day
    "steps_k": 10.0,             # thousands of steps in the day
}


def _read_all(folder, pattern):
    """Every JSON matching the pattern, concatenated: the export splits them into 100-day blocks."""
    rows = []
    for path in sorted(Path(folder).glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, list) and data and isinstance(data[0], dict) and "summarizedActivitiesExport" in data[0]:
            data = data[0]["summarizedActivitiesExport"]
        if isinstance(data, list):
            rows.extend(data)
    return rows


def load_sleep(folder=GARMIN_DIR):
    """One row per night, indexed by the morning it ended."""
    rows = []
    for r in _read_all(folder, "*sleepData.json"):
        # Nights the watch did not record are in the file as an empty entry, with only "retro"
        if not r.get("calendarDate"):
            continue
        total = sum(r.get(k) or 0 for k in
                    ("deepSleepSeconds", "lightSleepSeconds", "remSleepSeconds"))
        scores = r.get("sleepScores") or {}
        rows.append({
            "date": pd.to_datetime(r["calendarDate"]).normalize(),
            "sleep_h": total / 3600,
            "deep_h": (r.get("deepSleepSeconds") or 0) / 3600,
            "rem_h": (r.get("remSleepSeconds") or 0) / 3600,
            "awake_h": (r.get("awakeSleepSeconds") or 0) / 3600,
            "sleep_quality": scores.get("overallScore"),
            "sleep_stress": r.get("avgSleepStress"),
            "respiration": r.get("averageRespiration"),
            "sleep_end": pd.to_datetime(r.get("sleepEndTimestampGMT")),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()


def load_daily(folder=GARMIN_DIR):
    """One row per day: stress, Body Battery, resting heart rate, steps, calories."""
    rows = []
    for r in _read_all(folder, "UDSFile_*.json"):
        if not r.get("calendarDate"):
            continue
        stress = {}
        for agg in ((r.get("allDayStress") or {}).get("aggregatorList") or []):
            if agg.get("type") == "TOTAL":
                stress = agg
        battery = {s.get("bodyBatteryStatType"): s.get("statsValue")
                   for s in ((r.get("bodyBattery") or {}).get("bodyBatteryStatList") or [])}
        rows.append({
            "date": pd.to_datetime(r["calendarDate"]).normalize(),
            "stress_avg": stress.get("averageStressLevel"),
            "stress_max": stress.get("maxStressLevel"),
            "body_battery_high": battery.get("HIGHEST"),
            "body_battery_low": battery.get("LOWEST"),
            "resting_hr": r.get("restingHeartRate"),
            "steps_k": (r.get("totalSteps") or 0) / 1000,
            "active_kcal": r.get("activeKilocalories"),
            "total_kcal": r.get("totalKilocalories"),
            "intensity_min": (r.get("moderateIntensityMinutes") or 0)
                             + 2 * (r.get("vigorousIntensityMinutes") or 0),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()


def load_activities(folder=GARMIN_DIR):
    """One row per workout, with the local start time."""
    rows = []
    for a in _read_all(folder, "*summarizedActivities.json"):
        start = a.get("startTimeLocal") or a.get("beginTimestamp")
        if not start or not a.get("duration"):
            continue
        rows.append({
            # startTimeLocal is already shifted to local time, so it is read without a time zone
            "start": pd.to_datetime(int(start), unit="ms"),
            "minutes": a["duration"] / 60000,
            "type": a.get("activityType"),
            "name": a.get("name"),
            "avg_hr": a.get("avgHr"),
            "max_hr": a.get("maxHr"),
            # the export stores energy in kilojoules: dividing by 4.1868 makes the basal
            # calories match the daily summary
            "kcal": (a.get("calories") or 0) / KJ_PER_KCAL,
            "training_effect": (a.get("aerobicTrainingEffect") or 0) + (a.get("anaerobicTrainingEffect") or 0),
        })
    if not rows:
        return pd.DataFrame(columns=["start", "minutes"])
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def garmin_features(index, folder=GARMIN_DIR):
    """
    The columns of GARMIN_FEATURES on the given 5-minute grid.

    The daily values (sleep, stress, Body Battery, steps) are constant through the day they belong
    to. The training load instead changes minute by minute: every workout adds its hours and then
    fades with a time constant of a day, so the model can see that this morning's session is still
    acting this evening.
    """
    index = pd.DatetimeIndex(index)
    df = pd.DataFrame(index=index)
    day = index.normalize()

    sleep, daily = load_sleep(folder), load_daily(folder)
    for table, cols in ((sleep, ["sleep_h", "sleep_quality"]),
                        (daily, ["stress_avg", "body_battery_low", "resting_hr", "steps_k"])):
        for c in cols:
            df[c] = table[c].reindex(day).to_numpy() if len(table) and c in table else np.nan

    acts = load_activities(folder)
    load = np.zeros(len(index), dtype=float)
    now = np.zeros(len(index), dtype=float)
    # Minutes since the epoch, on both sides. Not index.view("int64") against Timestamp.value:
    # the view follows the index's own resolution (pandas builds us or s indexes as readily as ns)
    # while .value is always nanoseconds, so the two differ by a factor of 1000 whenever the index
    # is not ns. Nothing raises: age_h comes out hugely negative, no sample counts as "after" the
    # workout, and every training column silently reads zero.
    minutes = (index - pd.Timestamp(0)).total_seconds().to_numpy() / 60
    for _, a in acts.iterrows():
        t0 = (a["start"] - pd.Timestamp(0)).total_seconds() / 60
        age_h = (minutes - t0) / 60
        after = age_h >= 0
        load[after] += (a["minutes"] / 60) * np.exp(-age_h[after] / TRAINING_TAU_H)
        now[(age_h >= 0) & (age_h * 60 <= a["minutes"])] = 1.0
    df["training_load"], df["training_now"] = load, now

    # Gaps: days before the watch, nights it was not worn. Zero is the right fill for the training
    # columns, because nothing happened, but a night with no record is not a night with no sleep:
    # the daily columns are filled with their own median, so the model sees an ordinary day instead
    # of an impossible one and the weights are not dragged around by made-up zeros.
    out = df[list(GARMIN_FEATURES)].copy()
    for c in out.columns:
        fill = 0.0 if c.startswith("training") else out[c].median()
        out[c] = out[c].fillna(fill if np.isfinite(fill) else 0.0)
    return out


def _span(values):
    """'first to last' for a date index or column, or MISSING when there is nothing."""
    import pandas as pd
    v = pd.Series(list(values)).dropna()
    if v.empty:
        return "MISSING"
    return f"{v.min():%Y-%m-%d} to {v.max():%Y-%m-%d}"


def main():
    parser = argparse.ArgumentParser(description="Reads the Garmin export and checks what it says about the glucose.")
    parser.add_argument("--folder", default=GARMIN_DIR)
    parser.add_argument("--out", help="save the daily table to this CSV")
    parser.add_argument("--events", default="data/events.csv")
    args = parser.parse_args()

    sleep, daily, acts = load_sleep(args.folder), load_daily(args.folder), load_activities(args.folder)
    if sleep.empty and daily.empty and acts.empty:
        raise SystemExit(f"No Garmin data in {args.folder}/: see the instructions at the top of this file.")

    print(f"Sleep:    {len(sleep):4d} nights   {_span(sleep.index)}")
    print(f"Daily:    {len(daily):4d} days     {_span(daily.index)}")
    print(f"Workouts: {len(acts):4d}           {_span(acts['start']) if not acts.empty else 'MISSING'}")

    missing = [name for name, frame, pattern in
               (("sleep", sleep, "*sleepData.json"),
                ("daily summaries", daily, "UDSFile_*.json"),
                ("workouts", acts, "*summarizedActivities.json"))
               if frame.empty]
    if missing:
        print(f"\nMissing from {args.folder}/: " + ", ".join(missing))
        print("The export splits each kind into ~100-day blocks: copy ALL the files matching")
        print("  *sleepData.json   UDSFile_*.json   *summarizedActivities.json")

    if not sleep.empty:
        print(f"\nSleep: {sleep['sleep_h'].mean():.1f} h a night on average "
              f"(deep {sleep['deep_h'].mean():.1f} h, REM {sleep['rem_h'].mean():.1f} h), "
              f"quality {sleep['sleep_quality'].mean():.0f}/100")
    if not daily.empty:
        print(f"Day:   stress {daily['stress_avg'].mean():.0f}, resting heart rate {daily['resting_hr'].mean():.0f}, "
              f"{daily['steps_k'].mean():.1f}k steps, {daily['active_kcal'].mean():.0f} active kcal")
    if not acts.empty:
        by_type = acts.groupby("type").agg(n=("minutes", "size"), minutes=("minutes", "mean"), kcal=("kcal", "mean"))
        print("\nWorkouts by type")
        for t, r in by_type.sort_values("n", ascending=False).iterrows():
            print(f"  {str(t):<22} {int(r['n']):3d} sessions, {r['minutes']:5.0f} min on average, {r['kcal']:4.0f} kcal")

    # What the data says about the glucose, on the days where both exist
    try:
        from data_io.load_libre import GLUCOSE_FILE, load_libre
        glucose, _ = load_libre(GLUCOSE_FILE)
    except Exception as e:
        print(f"\n(no glucose data: {e})")
        return
    g = glucose.to_frame("cgm")
    g["date"] = g.index.normalize()
    per_day = g.groupby("date")["cgm"].agg(mean="mean", sd="std",
                                           tir=lambda s: 100 * ((s >= 70) & (s <= 180)).mean())
    table = per_day.join(daily, how="inner").join(sleep[["sleep_h", "sleep_quality"]], how="left")
    # Training of the day before: its effect on sensitivity lasts into the next day
    load = pd.Series(0.0, index=per_day.index)
    for _, a in acts.iterrows():
        d = a["start"].normalize()
        for shift, weight in ((0, 1.0), (1, 0.5)):
            key = d + pd.Timedelta(days=shift)
            if key in load.index:
                load[key] += weight * a["minutes"] / 60
    table["training_load"] = load.reindex(table.index)

    print(f"\nDays with both glucose and Garmin data: {len(table)}")
    print("Correlation with the glucose of the day (-1 lowers it, +1 raises it)")
    for col in ("training_load", "sleep_h", "sleep_quality", "stress_avg", "resting_hr", "steps_k", "body_battery_low"):
        sub = table[[col, "mean", "sd", "tir"]].dropna()
        if len(sub) < 10:
            continue
        print(f"  {col:<18} mean {sub[col].corr(sub['mean']):+.2f}   "
              f"variability {sub[col].corr(sub['sd']):+.2f}   time in range {sub[col].corr(sub['tir']):+.2f}"
              f"   ({len(sub)} days)")
    print("\nThese are correlations, not causes: a day with more training is also a different day "
          "in many other ways.")

    if args.out:
        table.to_csv(args.out, float_format="%.2f")
        print(f"\nDaily table saved in {args.out}")


if __name__ == "__main__":
    main()
