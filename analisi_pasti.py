"""
Effetto di grassi, proteine e fibre sui pasti registrati, con lo stesso modello di envG.py.

Uso:
    python analisi_pasti.py
    python analisi_pasti.py data/pasti_registrati.csv --out results/pasti --show

Aggiunge al registro le colonne calcolate dal modello e salva un grafico con le curve di assorbimento
di ogni pasto: zuccheri, carboidrati complessi (rallentati da grassi e fibre) ed effetto ritardato
di grassi e proteine (metodo di Varsavia).
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from env import Gluco_env, absorbed_fraction

DT = 5
HOURS = 8


def meal_components(row, env):
    # Stesse regole di Gluco_env._start_meal
    stretch = min(2.5, 1 + 0.012 * row["grassi_g"] + 0.025 * row["fibre_g"])
    fpu = (4 * row["proteine_g"] + 9 * row["grassi_g"]) / 100
    return {
        "zuccheri": (row["zuccheri_g"], env.theta_sugar),
        "carbo complessi": (row["carboidrati_g"] - row["zuccheri_g"], env.theta_complex * stretch),
        "grassi e proteine": (fpu * env.fpu_carb_equiv, env.theta_fpu),
    }, stretch, fpu


def absorption_rate(grams, theta, minutes):
    # Grammi assorbiti in ogni intervallo di 5 minuti, riportati a grammi per ora
    frac = np.array([absorbed_fraction(t + DT, theta) - absorbed_fraction(t, theta) for t in minutes])
    return grams * frac * 60 / DT


def main():
    parser = argparse.ArgumentParser(description="Effetto dei macronutrienti sui pasti registrati")
    parser.add_argument("csv", nargs="?", default="data/pasti_registrati.csv", help="registro dei pasti")
    parser.add_argument("--out", default="results/pasti", help="cartella per il grafico")
    parser.add_argument("--show", action="store_true", help="mostra il grafico oltre a salvarlo")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    env = Gluco_env()
    meals = pd.read_csv(args.csv)
    minutes = np.arange(0, HOURS * 60, DT)

    rows = []
    curves = []
    for _, m in meals.iterrows():
        comps, stretch, fpu = meal_components(m, env)
        complex_theta = comps["carbo complessi"][1]
        fpu_grams = comps["grassi e proteine"][0]
        total = sum(absorption_rate(g, th, minutes) for g, th in comps.values())
        rows.append({
            "rallentamento_carbo": round(stretch, 2),                        # 1 = nessun rallentamento
            "picco_zuccheri_min": round(env.theta_sugar),
            "picco_carbo_complessi_min": round(complex_theta),
            "carbo_equiv_grassi_proteine_g": round(fpu_grams, 1),
            "picco_grassi_proteine_min": round(env.theta_fpu),
            "riduzione_sensibilita_pct": round(100 * min(0.25, env.fat_resistance * m["grassi_g"]), 1),
            "picco_assorbimento_totale_min": int(minutes[np.argmax(total)]),
            "assorbito_dopo_3h_pct": round(100 * sum(
                g * absorbed_fraction(180, th) for g, th in comps.values()) / sum(g for g, _ in comps.values()), 1),
        })
        curves.append((m, comps, total))

    # Si ricalcolano sempre da zero, così il registro resta coerente se cambiano i parametri di envG.py
    derived = pd.DataFrame(rows)
    meals = pd.concat([meals.drop(columns=[c for c in derived.columns if c in meals.columns]), derived], axis=1)
    meals.to_csv(args.csv, index=False)

    cols = ["data", "ora", "pasto", "carboidrati_g", "grassi_g", "fibre_g"] + list(derived.columns)
    print(meals[cols].to_string(index=False))

    # Un grafico per pasto: contributo di ogni componente all'assorbimento
    n = len(curves)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.8 * n), squeeze=False)
    colors = {"zuccheri": "#e74c3c", "carbo complessi": "#f39c12", "grassi e proteine": "#8e44ad"}
    for ax, (m, comps, total) in zip(axes[:, 0], curves):
        hours = minutes / 60
        for name, (grams, theta) in comps.items():
            ax.fill_between(hours, absorption_rate(grams, theta, minutes), color=colors[name], alpha=0.25)
            ax.plot(hours, absorption_rate(grams, theta, minutes), color=colors[name], linewidth=1.5,
                    label=f"{name}: {grams:.0f} g, picco a {theta:.0f} min")
        ax.plot(hours, total, color="black", linewidth=2.2, label="totale")
        ax.set_title(f"{m['pasto']} {m['data']} {m['ora']}: C {m['carboidrati_g']:.0f} g, "
                     f"G {m['grassi_g']:.0f} g, P {m['proteine_g']:.0f} g, F {m['fibre_g']:.0f} g")
        ax.set_xlabel("Ore dopo l'inizio del pasto")
        ax.set_ylabel("Assorbimento [g/h]")
        ax.set_xlim(0, HOURS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curve_pasti.png"), dpi=120)
    print(f"\nRegistro aggiornato: {args.csv}\nGrafico salvato in: {os.path.join(args.out, 'curve_pasti.png')}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
