"""
Lettura e analisi dell'export CSV di LibreView (FreeStyle Libre 3).

Uso:
    python load_libre.py data/mio_export.csv
    python load_libre.py data/mio_export.csv --out results/libre --show

Produce:
    - statistiche cliniche (Time in Range, media, variabilità, GMI)
    - grafici: andamento completo, profilo medio nelle 24 ore (AGP),
      risposta glicemica dopo i pasti, Time in Range
    - analisi delle notti: deriva di base e fenomeno alba, con i valori suggeriti per envG.py
    - CSV puliti: glicemia ogni 5 minuti, glicemia oraria (come lo step del simulatore),
      eventi (insulina e carboidrati)

I dati restano in locale: la cartella data/ e quella dei risultati sono escluse da git.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

MMOL_TO_MGDL = 18.016

# Posizione delle colonne nell'export LibreView (uguale in tutte le lingue)
COL_TIMESTAMP = 2
COL_RECORD_TYPE = 3
COL_HISTORIC = 4
COL_SCAN = 5
COL_RAPID_INSULIN = 7
COL_CARBS = 9
COL_LONG_INSULIN = 12

DATE_FORMATS = [
    "%d-%m-%Y %H:%M", "%m-%d-%Y %H:%M", "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M", "%d.%m.%Y %H:%M",
    "%d-%m-%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%d.%m.%Y %H:%M:%S",
    "%m/%d/%Y %I:%M %p", "%m-%d-%Y %I:%M %p",
]


def read_raw(path):
    # La prima riga di LibreView è di metadati (nome, data di generazione): l'header vero
    # è la prima riga con molti campi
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
        raise ValueError("Non trovo l'intestazione delle colonne: è davvero un export di LibreView?")

    df = pd.read_csv(path, sep=sep, skiprows=header_idx, dtype=str,
                     encoding="utf-8-sig", keep_default_na=False)
    return df


def to_number(series):
    # Gestisce anche la virgola decimale (es. "5,6" mmol/L)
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
        # A parità di risultato si preferisce il formato europeo (giorno prima del mese)
        if ok > best_ok:
            best_fmt, best_ok = fmt, ok

    if best_ok < 0.9:
        raise ValueError(f"Formato data non riconosciuto (esempio: '{s.iloc[0]}')")

    # Se tutti i giorni sono <= 12 giorno e mese sono ambigui
    if dayfirst is None and best_fmt.startswith("%d"):
        swapped = best_fmt.replace("%d", "#").replace("%m", "%d").replace("#", "%m")
        if pd.to_datetime(s, format=swapped, errors="coerce").notna().mean() >= best_ok:
            print("ATTENZIONE: date ambigue (giorno e mese entrambi <= 12). "
                  "Assumo giorno/mese; usa --monthfirst se è il contrario.")

    return pd.to_datetime(s, format=best_fmt, errors="coerce")


def load_libre(path, dayfirst=None):
    raw = read_raw(path)
    cols = raw.columns
    print(f"Colonne usate: timestamp='{cols[COL_TIMESTAMP]}', tipo='{cols[COL_RECORD_TYPE]}', "
          f"glicemia='{cols[COL_HISTORIC]}'")

    df = pd.DataFrame({
        "timestamp": parse_timestamps(raw.iloc[:, COL_TIMESTAMP], dayfirst),
        "record_type": to_number(raw.iloc[:, COL_RECORD_TYPE]),
        "historic": to_number(raw.iloc[:, COL_HISTORIC]),
        "scan": to_number(raw.iloc[:, COL_SCAN]),
        "rapid_insulin": to_number(raw.iloc[:, COL_RAPID_INSULIN]),
        "carbs": to_number(raw.iloc[:, COL_CARBS]),
        "long_insulin": to_number(raw.iloc[:, COL_LONG_INSULIN]),
    }).dropna(subset=["timestamp"])

    # Conversione da mmol/L se necessario
    unit_mmol = "mmol" in cols[COL_HISTORIC].lower() or df["historic"].median() < 30
    if unit_mmol:
        df[["historic", "scan"]] *= MMOL_TO_MGDL
        print("Unità rilevata: mmol/L (convertita in mg/dL)")

    # Glicemia storica (Record Type 0), un valore ogni 5 minuti sul Libre 3
    glucose = (df[df["record_type"] == 0][["timestamp", "historic"]]
               .rename(columns={"historic": "glucose"})
               .dropna()
               .drop_duplicates("timestamp")
               .sort_values("timestamp")
               .set_index("timestamp")["glucose"])

    # Eventi registrati nell'app (insulina e carboidrati)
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
        "periodo": f"{glucose.index[0]:%d/%m/%Y} - {glucose.index[-1]:%d/%m/%Y} ({days:.1f} giorni)",
        "letture": len(g),
        "intervallo": f"{interval.total_seconds() / 60:.0f} min",
        "copertura sensore": f"{100 * len(g) / expected:.1f}%",
        "media": f"{mean:.1f} mg/dL",
        "deviazione standard": f"{g.std():.1f} mg/dL",
        "CV": f"{100 * g.std() / mean:.1f}% (obiettivo <= 36%)",
        "GMI": f"{3.31 + 0.02392 * mean:.1f}%",
        "< 54 (molto bassa)": f"{100 * (g < 54).mean():.1f}% (obiettivo < 1%)",
        "54-69 (bassa)": f"{100 * ((g >= 54) & (g < 70)).mean():.1f}%",
        "70-180 (in range)": f"{100 * ((g >= 70) & (g <= 180)).mean():.1f}% (obiettivo > 70%)",
        "181-250 (alta)": f"{100 * ((g > 180) & (g <= 250)).mean():.1f}%",
        "> 250 (molto alta)": f"{100 * (g > 250).mean():.1f}% (obiettivo < 5%)",
    }


def meal_responses(glucose, events, hours=5, min_carbs=10):
    # Per ogni pasto registrato: curva della glicemia nelle ore successive, relativa al valore di partenza
    meals = events[events["carbs"] >= min_carbs]
    grid = pd.timedelta_range(0, pd.Timedelta(hours=hours), freq="15min")
    readings_per_hour = pd.Timedelta(hours=1) / glucose.index.to_series().diff().median()
    curves = []
    for _, m in meals.iterrows():
        window = glucose[m["timestamp"] - pd.Timedelta(minutes=15): m["timestamp"] + pd.Timedelta(hours=hours)]
        if len(window) < 0.7 * hours * readings_per_hour:   # finestra con troppi buchi
            continue
        # Insulina rapida registrata entro 30 minuti dal pasto (spesso è in una riga separata)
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
    # Di notte, senza pasti né boli, la glicemia dipende solo da basale, fegato e ormoni:
    # è il momento migliore per stimare la deriva di base e il fenomeno alba del simulatore
    interval = glucose.index.to_series().diff().median()
    expected = pd.Timedelta(hours=dawn[1] - early[0]) / interval
    nights = []
    for day in glucose.index.normalize().unique():
        start = day + pd.Timedelta(hours=early[0])
        end = day + pd.Timedelta(hours=dawn[1])
        g = glucose[start:end]
        reason = None
        if len(g) < 0.8 * expected:
            reason = "dati mancanti"
        elif ((events["timestamp"] >= start - pd.Timedelta(hours=3)) & (events["timestamp"] <= end)
              & ((events["carbs"] > 0) | (events["rapid_insulin"] > 0))).any():
            reason = "pasto o bolo registrato"
        elif g.min() < 70:
            reason = "ipoglicemia (o sensore schiacciato)"
        elif (g.rolling("30min").max() - g.rolling("30min").min()).max() > 40:
            reason = "salita/discesa rapida (pasto o correzione non registrati?)"

        row = {"notte": day.date(), "esclusa": reason}
        if reason is None:
            hours = (g.index - day).total_seconds() / 3600
            e = (hours >= early[0]) & (hours < early[1])
            d = (hours >= dawn[0]) & (hours <= dawn[1])
            row["glicemia_00"] = g.iloc[0]
            row["pendenza_notte"] = np.polyfit(hours[e], g.values[e], 1)[0]   # mg/dL/h
            row["pendenza_alba"] = np.polyfit(hours[d], g.values[d], 1)[0]
            row["effetto_alba"] = row["pendenza_alba"] - row["pendenza_notte"]
            row["curve"] = g
        nights.append(row)

    nights = pd.DataFrame(nights)
    valid = nights[nights["esclusa"].isna()]

    print(f"\n--- Notti ({early[0]:02d}:00-{dawn[1]:02d}:00): {len(valid)} valide su {len(nights)} ---")
    if not nights["esclusa"].dropna().empty:
        for reason, n in nights["esclusa"].value_counts().items():
            print(f"  escluse per {reason}: {n}")
    if len(valid) < 3:
        print("Troppo poche notti valide per una stima affidabile.")
        nights.drop(columns="curve", errors="ignore").to_csv(os.path.join(out_dir, "notti.csv"), index=False)
        return nights

    # Variazioni orarie nella parte stabile della notte: stimano il rumore della deriva basale
    hourly_changes = np.concatenate([
        c[(c.index - c.index[0].normalize()) < pd.Timedelta(hours=early[1])].resample("1h").mean().diff().dropna().values
        for c in valid["curve"]])
    drift_mean = valid["pendenza_notte"].median()
    drift_sd = hourly_changes.std()
    dawn_effect = valid["effetto_alba"].median()

    print(f"Deriva notturna (mediana): {drift_mean:+.1f} mg/dL/h, "
          f"variabilità ora per ora: {drift_sd:.1f} mg/dL/h")
    print(f"Effetto alba (mediana): {dawn_effect:+.1f} mg/dL/h tra le {dawn[0]} e le {dawn[1]}, "
          f"IQR {valid['effetto_alba'].quantile(0.25):+.1f} / {valid['effetto_alba'].quantile(0.75):+.1f}")
    print("Valori suggeriti per envG.py:")
    print(f"  basal_drift = np_random.normal({drift_mean:.1f}, {drift_sd:.1f})   "
          f"# oggi: uniform(-10, 10), cioè media 0 e dev. std 5.8")
    print(f"  tra le {dawn[0]} e le {dawn[1]}: gluco_level += {dawn_effect:.1f}   # fenomeno alba, oggi assente")
    print("Attenzione: queste stime includono l'effetto della tua insulina basale. "
          "Se cambi dose, cambiano anche loro.")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    for c in valid["curve"]:
        h = (c.index - c.index[0].normalize()).total_seconds() / 3600
        ax.plot(h, c.values - c.iloc[0], color="gray", alpha=0.3, linewidth=0.8)
    grid = np.arange(early[0], dawn[1] + 0.01, 0.25)
    aligned = [np.interp(grid, (c.index - c.index[0].normalize()).total_seconds() / 3600, c.values - c.iloc[0])
               for c in valid["curve"]]
    ax.plot(grid, np.median(aligned, axis=0), color="purple", linewidth=2.5, label=f"Mediana su {len(valid)} notti")
    ax.axvspan(dawn[0], dawn[1], color="orange", alpha=0.1, label="Finestra alba")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Ora")
    ax.set_ylabel("Variazione rispetto a mezzanotte [mg/dL]")
    ax.set_title("Glicemia notturna")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.hist(valid["effetto_alba"], bins=12, color="orange", edgecolor="black", alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Effetto alba [mg/dL/h]")
    ax.set_ylabel("Numero di notti")
    ax.set_title("Distribuzione dell'effetto alba")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "notti.png"), dpi=120)

    nights.drop(columns="curve").to_csv(os.path.join(out_dir, "notti.csv"), index=False)
    return nights


def plot_all(glucose, events, out_dir, show):
    # 1. Andamento completo
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(glucose.index, glucose.values, color="blue", linewidth=0.8)
    ax.axhspan(70, 180, color="green", alpha=0.15)
    ax.axhline(70, color="red", linestyle="--", linewidth=1)
    ax.axhline(250, color="red", linestyle="--", linewidth=1)
    meals = events[events["carbs"] > 0]
    ax.scatter(meals["timestamp"], [20] * len(meals), marker="^", color="orange", label="Pasto registrato")
    ax.set_ylim(0, 400)
    ax.set_ylabel("Glicemia [mg/dL]")
    ax.set_title("Glicemia Libre 3")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "glicemia_completa.png"), dpi=120)

    # 2. Profilo medio nelle 24 ore (AGP)
    tod = glucose.groupby(glucose.index.hour + (glucose.index.minute // 15) / 4)
    q = tod.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(q.index, q[0.05], q[0.95], color="blue", alpha=0.12, label="5-95%")
    ax.fill_between(q.index, q[0.25], q[0.75], color="blue", alpha=0.3, label="25-75%")
    ax.plot(q.index, q[0.5], color="blue", linewidth=2, label="Mediana")
    ax.axhspan(70, 180, color="green", alpha=0.1)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(0, 400)
    ax.set_xlabel("Ora del giorno")
    ax.set_ylabel("Glicemia [mg/dL]")
    ax.set_title("Profilo glicemico medio nelle 24 ore (AGP)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "profilo_24h.png"), dpi=120)

    # 3. Risposta dopo i pasti
    grid, curves = meal_responses(glucose, events)
    if curves:
        hours = grid.total_seconds() / 3600
        fig, ax = plt.subplots(figsize=(10, 5))
        for c in curves:
            ax.plot(hours, c["curve"], color="gray", alpha=0.25, linewidth=0.8)
        ax.plot(hours, np.nanmean([c["curve"] for c in curves], axis=0), color="orange", linewidth=2.5,
                label=f"Media su {len(curves)} pasti")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Ore dopo il pasto")
        ax.set_ylabel("Variazione glicemia [mg/dL]")
        ax.set_title("Risposta glicemica dopo i pasti")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "risposta_pasti.png"), dpi=120)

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
    ax.set_ylabel('Percentuale del tempo (%)')
    ax.set_title('Time in Range - dati reali')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "time_in_range.png"), dpi=120)

    if show:
        plt.show()
    plt.close("all")
    return curves


def main():
    parser = argparse.ArgumentParser(description="Analisi dell'export CSV di LibreView")
    parser.add_argument("csv", help="file CSV esportato da LibreView")
    parser.add_argument("--out", default="results/libre", help="cartella per grafici e CSV puliti")
    parser.add_argument("--show", action="store_true", help="mostra i grafici oltre a salvarli")
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--dayfirst", action="store_true", help="forza il formato giorno/mese")
    order.add_argument("--monthfirst", action="store_true", help="forza il formato mese/giorno")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    dayfirst = True if args.dayfirst else False if args.monthfirst else None

    os.makedirs(args.out, exist_ok=True)
    glucose, events = load_libre(args.csv, dayfirst)
    if glucose.empty:
        raise SystemExit("Nessuna lettura storica trovata nel file.")

    print("\n--- Statistiche ---")
    for k, v in compute_stats(glucose).items():
        print(f"{k:>22}: {v}")

    analyze_nights(glucose, events, args.out)
    curves = plot_all(glucose, events, args.out, args.show)

    print(f"\n--- Pasti registrati: {int((events['carbs'] > 0).sum())}, analizzabili: {len(curves)} ---")
    if curves:
        meals = pd.DataFrame([{k: v for k, v in c.items() if k != "curve"} for c in curves])
        print(f"Aumento medio al picco: {meals['peak_rise'].mean():.0f} mg/dL, "
              f"dopo {meals['time_to_peak_h'].mean():.1f} ore in media")
        meals.to_csv(os.path.join(args.out, "pasti.csv"), index=False)
    else:
        print("Registra carboidrati e insulina nell'app Libre per analizzare la risposta ai pasti.")

    # CSV puliti: ogni 5 minuti e orario (lo step del simulatore)
    glucose.to_frame().to_csv(os.path.join(args.out, "glicemia_5min.csv"))
    glucose.resample("1h").mean().to_frame().to_csv(os.path.join(args.out, "glicemia_oraria.csv"))
    events.to_csv(os.path.join(args.out, "eventi.csv"), index=False)
    print(f"\nGrafici e CSV salvati in: {args.out}")


if __name__ == "__main__":
    main()
