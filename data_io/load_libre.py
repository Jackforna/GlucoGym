"""
Loading and analysis of the LibreView CSV export (FreeStyle Libre 3).

Usage:
    python load_libre.py                      (reads data/glucose_storic.csv)
    python load_libre.py data/my_export.csv
    python load_libre.py --out results/libre --show

Produces:
    - clinical statistics (Time in Range, mean, variability, GMI)
    - plots: full trace, average 24-hour profile (AGP),
      glucose response after meals, Time in Range
    - night analysis: baseline drift and dawn phenomenon, with suggested values for env.py
    - clean CSVs: glucose every 5 minutes, hourly glucose, events (insulin and carbohydrates)

Data stays local: the data/ folder and the results folder are excluded from git.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

MMOL_TO_MGDL = 18.016

# Column positions in the LibreView export (the same in every language)
COL_TIMESTAMP = 2
COL_RECORD_TYPE = 3
COL_HISTORIC = 4
COL_SCAN = 5
COL_RAPID_INSULIN = 7
COL_CARBS = 9
COL_LONG_INSULIN = 12
GLUCOSE_FILE = "data/glucose_storic.csv"   # LibreView export used by default by every script
SCAN_MIN_DISTANCE = 3          # minutes: closer scans duplicate a historic value

DATE_FORMATS = [
    "%d-%m-%Y %H:%M", "%m-%d-%Y %H:%M", "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M", "%d.%m.%Y %H:%M",
    "%d-%m-%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d.%m.%Y %H:%M:%S",
    "%m/%d/%Y %I:%M %p", "%m-%d-%Y %I:%M %p",
]


def read_raw(path):
    # The first LibreView row holds metadata (name, export date): the real header
    # is the first row with many fields
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()

    header_idx, sep = None, None
    for i, line in enumerate(lines[:10]):
        for s in (",", ";", "\t"):
            if line.count(s) >= 10:
                header_idx, sep = i, s
                break
        if header_idx is not None:
            break
    if header_idx is None:
        raise ValueError("Column header not found: is this really a LibreView export?")

    df = pd.read_csv(path, sep=sep, skiprows=header_idx, dtype=str,
                     encoding="utf-8-sig", keep_default_na=False)
    return df


def to_number(series):
    # Also handles the decimal comma (e.g. "5,6" mmol/L)
    return pd.to_numeric(series.str.strip().str.replace(",", ".", regex=False), errors="coerce")


def parse_timestamps(series, dayfirst=None):
    s = series.str.strip()
    best_fmt, best_ok = None, -1
    candidates = DATE_FORMATS
    if dayfirst is True:
        candidates = [f for f in DATE_FORMATS if not f.startswith("%m")]
    elif dayfirst is False:
        candidates = [f for f in DATE_FORMATS if not f.startswith("%d")]

    for fmt in candidates:
        ok = pd.to_datetime(s, format=fmt, errors="coerce").notna().mean()
        # On a tie the European format (day before month) is preferred
        if ok > best_ok:
            best_fmt, best_ok = fmt, ok

    if best_ok < 0.9:
        raise ValueError(f"Date format not recognized (example: '{s.iloc[0]}')")

    # If all days are <= 12, day and month are ambiguous
    if dayfirst is None and best_fmt.startswith("%d"):
        swapped = best_fmt.replace("%d", "#").replace("%m", "%d").replace("#", "%m")
        if pd.to_datetime(s, format=swapped, errors="coerce").notna().mean() >= best_ok:
            print("WARNING: ambiguous dates (day and month both <= 12). "
                  "Assuming day/month; use --monthfirst if it is the other way round.")

    return pd.to_datetime(s, format=best_fmt, errors="coerce")


def load_libre(path, dayfirst=None, include_scans=True):
    raw = read_raw(path)
    cols = raw.columns
    print(f"Columns used: timestamp='{cols[COL_TIMESTAMP]}', type='{cols[COL_RECORD_TYPE]}', "
          f"glucose='{cols[COL_HISTORIC]}'")

    df = pd.DataFrame({
        "timestamp": parse_timestamps(raw.iloc[:, COL_TIMESTAMP], dayfirst),
        "record_type": to_number(raw.iloc[:, COL_RECORD_TYPE]),
        "historic": to_number(raw.iloc[:, COL_HISTORIC]),
        "scan": to_number(raw.iloc[:, COL_SCAN]),
        "rapid_insulin": to_number(raw.iloc[:, COL_RAPID_INSULIN]),
        "carbs": to_number(raw.iloc[:, COL_CARBS]),
        "long_insulin": to_number(raw.iloc[:, COL_LONG_INSULIN]),
    }).dropna(subset=["timestamp"])

    # Convert from mmol/L if needed
    unit_mmol = "mmol" in cols[COL_HISTORIC].lower() or df["historic"].median() < 30
    if unit_mmol:
        df[["historic", "scan"]] *= MMOL_TO_MGDL
        print("Unit detected: mmol/L (converted to mg/dL)")

    # Historic glucose (Record Type 0): one value every 5 minutes from the Libre 3 app,
    # every 15 minutes from the LibreLink app
    glucose = (df[df["record_type"] == 0][["timestamp", "historic"]]
               .rename(columns={"historic": "glucose"})
               .dropna()
               .drop_duplicates("timestamp")
               .sort_values("timestamp")
               .set_index("timestamp")["glucose"])

    # Scans (Record Type 1) fill the 15-minute history: a scan is kept only when no historic
    # value is within SCAN_MIN_DISTANCE minutes, so the 5-minute Libre 3 periods stay unchanged
    if include_scans:
        scans = (df[df["record_type"] == 1][["timestamp", "scan"]]
                 .dropna()
                 .drop_duplicates("timestamp")
                 .sort_values("timestamp"))
        if len(scans) and len(glucose):
            hist_t = glucose.index.values
            pos = np.searchsorted(hist_t, scans["timestamp"].values)
            before = hist_t[np.clip(pos - 1, 0, len(hist_t) - 1)]
            after = hist_t[np.clip(pos, 0, len(hist_t) - 1)]
            gap = np.minimum(np.abs(scans["timestamp"].values - before), np.abs(after - scans["timestamp"].values))
            far = gap >= np.timedelta64(SCAN_MIN_DISTANCE, "m")
            extra = scans[far].set_index("timestamp")["scan"].rename("glucose")
            glucose = pd.concat([glucose, extra]).sort_index()
            glucose = glucose[~glucose.index.duplicated()]
            print(f"Scans added where the history is every 15 minutes: {far.sum()}")

    # Events logged in the app (insulin and carbohydrates)
    events = (df[["timestamp", "rapid_insulin", "long_insulin", "carbs"]]
              .dropna(how="all", subset=["rapid_insulin", "long_insulin", "carbs"])
              .sort_values("timestamp")
              .reset_index(drop=True))

    return glucose, events


def compute_stats(glucose):
    g = glucose.values
    days = (glucose.index[-1] - glucose.index[0]).total_seconds() / 86400
    interval = glucose.index.to_series().diff().median()
    expected = (glucose.index[-1] - glucose.index[0]) / interval + 1
    mean = g.mean()

    return {
        "period": f"{glucose.index[0]:%d/%m/%Y} - {glucose.index[-1]:%d/%m/%Y} ({days:.1f} days)",
        "readings": len(g),
        "interval": f"{interval.total_seconds() / 60:.0f} min",
        "sensor coverage": f"{100 * len(g) / expected:.1f}%",
        "mean": f"{mean:.1f} mg/dL",
        "standard deviation": f"{g.std():.1f} mg/dL",
        "CV": f"{100 * g.std() / mean:.1f}% (target <= 36%)",
        "GMI": f"{3.31 + 0.02392 * mean:.1f}%",
        "< 54 (very low)": f"{100 * (g < 54).mean():.1f}% (target < 1%)",
        "54-69 (low)": f"{100 * ((g >= 54) & (g < 70)).mean():.1f}%",
        "70-180 (in range)": f"{100 * ((g >= 70) & (g <= 180)).mean():.1f}% (target > 70%)",
        "181-250 (high)": f"{100 * ((g > 180) & (g <= 250)).mean():.1f}%",
        "> 250 (very high)": f"{100 * (g > 250).mean():.1f}% (target < 5%)",
    }


def meal_responses(glucose, events, hours=5, min_carbs=10):
    # For each logged meal: glucose curve over the following hours, relative to the starting value
    meals = events[events["carbs"] >= min_carbs]
    grid = pd.timedelta_range(0, pd.Timedelta(hours=hours), freq="15min")
    readings_per_hour = pd.Timedelta(hours=1) / glucose.index.to_series().diff().median()
    curves = []
    for _, m in meals.iterrows():
        window = glucose[m["timestamp"] - pd.Timedelta(minutes=15): m["timestamp"] + pd.Timedelta(hours=hours)]
        if len(window) < 0.7 * hours * readings_per_hour:   # window with too many gaps
            continue
        # Rapid-acting insulin logged within 30 minutes of the meal (often on a separate row)
        near = events[(events["timestamp"] - m["timestamp"]).abs() <= pd.Timedelta(minutes=30)]
        insulin = near["rapid_insulin"].sum(min_count=1)
        start = window[:m["timestamp"]]
        if start.empty:
            continue
        rel = window[m["timestamp"]:] - start.iloc[-1]
        rel.index = rel.index - m["timestamp"]
        curve = rel.reindex(rel.index.union(grid)).interpolate("time").reindex(grid)
        curves.append({
            "timestamp": m["timestamp"],
            "carbs": m["carbs"],
            "insulin": insulin,
            "start": start.iloc[-1],
            "peak_rise": curve.max(),
            "time_to_peak_h": curve.idxmax().total_seconds() / 3600,
            "curve": curve.values,
        })
    return grid, curves


def analyze_nights(glucose, events, out_dir, early=(0, 3), dawn=(3, 7)):
    # At night, with no meals or boluses, glucose depends only on basal insulin, liver and hormones:
    # the best time to estimate the simulator's baseline drift and dawn phenomenon
    interval = glucose.index.to_series().diff().median()
    expected = pd.Timedelta(hours=dawn[1] - early[0]) / interval
    nights = []
    for day in glucose.index.normalize().unique():
        start = day + pd.Timedelta(hours=early[0])
        end = day + pd.Timedelta(hours=dawn[1])
        g = glucose[start:end]
        reason = None
        if len(g) < 0.8 * expected:
            reason = "missing data"
        elif ((events["timestamp"] >= start - pd.Timedelta(hours=3)) & (events["timestamp"] <= end)
              & ((events["carbs"] > 0) | (events["rapid_insulin"] > 0))).any():
            reason = "logged meal or bolus"
        elif g.min() < 70:
            reason = "hypoglycemia (or compressed sensor)"
        elif (g.rolling("30min").max() - g.rolling("30min").min()).max() > 40:
            reason = "fast rise/fall (unlogged meal or correction?)"

        row = {"night": day.date(), "excluded": reason}
        if reason is None:
            hours = (g.index - day).total_seconds() / 3600
            e = (hours >= early[0]) & (hours < early[1])
            d = (hours >= dawn[0]) & (hours <= dawn[1])
            row["glucose_00"] = g.iloc[0]
            row["night_slope"] = np.polyfit(hours[e], g.values[e], 1)[0]   # mg/dL/h
            row["dawn_slope"] = np.polyfit(hours[d], g.values[d], 1)[0]
            row["dawn_effect"] = row["dawn_slope"] - row["night_slope"]
            row["curve"] = g
        nights.append(row)

    nights = pd.DataFrame(nights)
    valid = nights[nights["excluded"].isna()]

    print(f"\n--- Nights ({early[0]:02d}:00-{dawn[1]:02d}:00): {len(valid)} valid out of {len(nights)} ---")
    if not nights["excluded"].dropna().empty:
        for reason, n in nights["excluded"].value_counts().items():
            print(f"  excluded for {reason}: {n}")
    if len(valid) < 3:
        print("Too few valid nights for a reliable estimate.")
        nights.drop(columns="curve", errors="ignore").to_csv(os.path.join(out_dir, "nights.csv"), index=False)
        return nights

    # Hourly changes in the stable part of the night: they estimate the noise of the basal drift
    hourly_changes = np.concatenate([
        c[(c.index - c.index[0].normalize()) < pd.Timedelta(hours=early[1])].resample("1h").mean().diff().dropna().values
        for c in valid["curve"]])
    drift_mean = valid["night_slope"].median()
    drift_sd = hourly_changes.std()
    dawn_effect = valid["dawn_effect"].median()

    print(f"Night drift (median): {drift_mean:+.1f} mg/dL/h, "
          f"hour-to-hour variability: {drift_sd:.1f} mg/dL/h")
    print(f"Dawn effect (median): {dawn_effect:+.1f} mg/dL/h between {dawn[0]} and {dawn[1]} am, "
          f"IQR {valid['dawn_effect'].quantile(0.25):+.1f} / {valid['dawn_effect'].quantile(0.75):+.1f}")
    print("Suggested values for env.py:")
    print(f"  self.drift_day_sd = {drift_sd:.1f}   # night drift: median {drift_mean:+.1f} mg/dL/h")
    print(f"  self.dawn_mean = {dawn_effect:.1f}   # dawn phenomenon between {dawn[0]} and {dawn[1]} am")
    print("Note: these estimates include the effect of your basal insulin. "
          "If the dose changes, they change too.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    for c in valid["curve"]:
        h = (c.index - c.index[0].normalize()).total_seconds() / 3600
        ax.plot(h, c.values - c.iloc[0], color="gray", alpha=0.3, linewidth=0.8)
    grid = np.arange(early[0], dawn[1] + 0.01, 0.25)
    aligned = [np.interp(grid, (c.index - c.index[0].normalize()).total_seconds() / 3600, c.values - c.iloc[0])
               for c in valid["curve"]]
    ax.plot(grid, np.median(aligned, axis=0), color="purple", linewidth=2.5, label=f"Median over {len(valid)} nights")
    ax.axvspan(dawn[0], dawn[1], color="orange", alpha=0.1, label="Dawn window")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Change from midnight [mg/dL]")
    ax.set_title("Night glucose")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.hist(valid["dawn_effect"], bins=12, color="orange", edgecolor="black", alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Dawn effect [mg/dL/h]")
    ax.set_ylabel("Number of nights")
    ax.set_title("Distribution of the dawn effect")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "nights.png"), dpi=120)

    nights.drop(columns="curve").to_csv(os.path.join(out_dir, "nights.csv"), index=False)
    return nights


def plot_all(glucose, events, out_dir, show):
    # 1. Full trace
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(glucose.index, glucose.values, color="blue", linewidth=0.8)
    ax.axhspan(70, 180, color="green", alpha=0.15)
    ax.axhline(70, color="red", linestyle="--", linewidth=1)
    ax.axhline(250, color="red", linestyle="--", linewidth=1)
    meals = events[events["carbs"] > 0]
    ax.scatter(meals["timestamp"], [20] * len(meals), marker="^", color="orange", label="Logged meal")
    ax.set_ylim(0, 400)
    ax.set_ylabel("Glucose [mg/dL]")
    ax.set_title("Libre 3 glucose")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "glucose_full.png"), dpi=120)

    # 2. Average 24-hour profile (AGP)
    tod = glucose.groupby(glucose.index.hour + (glucose.index.minute // 15) / 4)
    q = tod.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(q.index, q[0.05], q[0.95], color="blue", alpha=0.12, label="5-95%")
    ax.fill_between(q.index, q[0.25], q[0.75], color="blue", alpha=0.3, label="25-75%")
    ax.plot(q.index, q[0.5], color="blue", linewidth=2, label="Median")
    ax.axhspan(70, 180, color="green", alpha=0.1)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(0, 400)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Glucose [mg/dL]")
    ax.set_title("Average 24-hour glucose profile (AGP)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "profile_24h.png"), dpi=120)

    # 3. Response after meals
    grid, curves = meal_responses(glucose, events)
    if curves:
        hours = grid.total_seconds() / 3600
        fig, ax = plt.subplots(figsize=(10, 5))
        for c in curves:
            ax.plot(hours, c["curve"], color="gray", alpha=0.25, linewidth=0.8)
        ax.plot(hours, np.nanmean([c["curve"] for c in curves], axis=0), color="orange", linewidth=2.5,
                label=f"Mean over {len(curves)} meals")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Hours after the meal")
        ax.set_ylabel("Glucose change [mg/dL]")
        ax.set_title("Glucose response after meals")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "meal_response.png"), dpi=120)

    # 4. Time in Range
    g = glucose.values
    labels = ['Very Low\n(<54)', 'Low\n(54-69)', 'In Range\n(70-180)', 'High\n(181-250)', 'Very High\n(>250)']
    perc = [100 * (g < 54).mean(), 100 * ((g >= 54) & (g < 70)).mean(), 100 * ((g >= 70) & (g <= 180)).mean(),
            100 * ((g > 180) & (g <= 250)).mean(), 100 * (g > 250).mean()]
    colors = ['#8b0000', '#ff4500', '#2ecc71', '#f39c12', '#e74c3c']
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, perc, color=colors, edgecolor='black', alpha=0.8)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontweight='bold')
    ax.set_ylim(0, max(perc) + 15)
    ax.set_ylabel('Percentage of time (%)')
    ax.set_title('Time in Range - real data')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "time_in_range.png"), dpi=120)

    if show:
        plt.show()
    plt.close("all")
    return curves


def main():
    parser = argparse.ArgumentParser(description="Analysis of the LibreView CSV export")
    parser.add_argument("csv", nargs="?", default=GLUCOSE_FILE, help=f"CSV file exported from LibreView (default {GLUCOSE_FILE})")
    parser.add_argument("--out", default="results/libre", help="output folder for plots and clean CSVs")
    parser.add_argument("--show", action="store_true", help="show the plots as well as saving them")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--dayfirst", action="store_true", help="force the day/month format")
    order.add_argument("--monthfirst", action="store_true", help="force the month/day format")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    dayfirst = True if args.dayfirst else False if args.monthfirst else None

    os.makedirs(args.out, exist_ok=True)
    glucose, events = load_libre(args.csv, dayfirst)
    if glucose.empty:
        raise SystemExit("No historic readings found in the file.")

    print("\n--- Statistics ---")
    for k, v in compute_stats(glucose).items():
        print(f"{k:>22}: {v}")

    analyze_nights(glucose, events, args.out)
    curves = plot_all(glucose, events, args.out, args.show)

    print(f"\n--- Logged meals: {int((events['carbs'] > 0).sum())}, usable: {len(curves)} ---")
    if curves:
        meals = pd.DataFrame([{k: v for k, v in c.items() if k != "curve"} for c in curves])
        print(f"Mean rise at peak: {meals['peak_rise'].mean():.0f} mg/dL, "
              f"after {meals['time_to_peak_h'].mean():.1f} hours on average")
        meals.to_csv(os.path.join(args.out, "meals.csv"), index=False)
    else:
        print("Log carbohydrates and insulin in the Libre app to analyze the meal response.")

    # Clean CSVs: every 5 minutes and hourly
    glucose.to_frame().to_csv(os.path.join(args.out, "glucose_5min.csv"))
    glucose.resample("1h").mean().to_frame().to_csv(os.path.join(args.out, "glucose_hourly.csv"))
    events.to_csv(os.path.join(args.out, "events.csv"), index=False)
    print(f"\nPlots and CSVs saved in: {args.out}")


if __name__ == "__main__":
    main()
