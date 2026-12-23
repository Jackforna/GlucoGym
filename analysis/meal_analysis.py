"""
Effect of fat, protein and fibre on the logged meals, using the same model as env.py.

Usage:
    python meal_analysis.py
    python meal_analysis.py data/logged_meals.csv --out results/meals --show

Adds the columns computed by the model to the meal log and saves a plot with the absorption curves
of each meal: sugars, complex carbohydrates (slowed down by fat and fibre) and the delayed effect
of fat and protein (Warsaw method).
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import Gluco_env, absorbed_fraction

DT = 5
HOURS = 8

# Column names of older (Italian) meal logs, renamed when the file is loaded
OLD_COLUMNS = {
    "data": "date", "ora": "time", "pasto": "meal",
    "carboidrati_g": "carbs_g", "zuccheri_g": "sugars_g", "proteine_g": "protein_g",
    "grassi_g": "fat_g", "fibre_g": "fiber_g",
}


def meal_components(row, env):
    # Same rules as Gluco_env._start_meal (defined once in Gluco_env.meal_components)
    comps = env.meal_components(row["carbs_g"], row["sugars_g"], row["protein_g"], row["fat_g"], row["fiber_g"])
    stretch = min(env.stretch_max, 1 + env.stretch_per_fat * row["fat_g"] + env.stretch_per_fiber * row["fiber_g"])
    fpu = (4 * row["protein_g"] + 9 * row["fat_g"]) / 100
    return {name: (grams, theta) for name, grams, theta, _ in comps}, stretch, fpu


def absorption_rate(grams, theta, minutes):
    # Grams absorbed in each 5-minute interval, scaled to grams per hour
    frac = np.array([absorbed_fraction(t + DT, theta) - absorbed_fraction(t, theta) for t in minutes])
    return grams * frac * 60 / DT


def main():
    parser = argparse.ArgumentParser(description="Effect of macronutrients on the logged meals")
    parser.add_argument("csv", nargs="?", default="data/logged_meals.csv", help="meal log")
    parser.add_argument("--out", default="results/meals", help="output folder for the plot")
    parser.add_argument("--show", action="store_true", help="show the plot as well as saving it")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    env = Gluco_env()
    meals = pd.read_csv(args.csv).rename(columns=OLD_COLUMNS)
    minutes = np.arange(0, HOURS * 60, DT)

    rows = []
    curves = []
    for _, m in meals.iterrows():
        comps, stretch, fpu = meal_components(m, env)
        complex_theta = comps["complex carbs"][1]
        fpu_grams = comps["fat and protein"][0]
        total = sum(absorption_rate(g, th, minutes) for g, th in comps.values())
        rows.append({
            "carb_slowdown": round(stretch, 2),                          # 1 = no slowdown
            "sugars_peak_min": round(env.theta_sugar),
            "complex_carbs_peak_min": round(complex_theta),
            "fat_protein_carb_equiv_g": round(fpu_grams, 1),
            "fat_protein_peak_min": round(env.theta_fpu),
            "sensitivity_reduction_pct": round(100 * env.fat_isf_reduction(m["fat_g"]), 1),
            "total_absorption_peak_min": int(minutes[np.argmax(total)]),
            "absorbed_after_3h_pct": round(100 * sum(
                g * absorbed_fraction(180, th) for g, th in comps.values()) / sum(g for g, _ in comps.values()), 1),
        })
        curves.append((m, comps, total))

    # Always recomputed from scratch, so the log stays consistent if the parameters in env.py change
    derived = pd.DataFrame(rows)
    meals = pd.concat([meals.drop(columns=[c for c in derived.columns if c in meals.columns]), derived], axis=1)
    meals.to_csv(args.csv, index=False)

    cols = ["date", "time", "meal", "carbs_g", "fat_g", "fiber_g"] + list(derived.columns)
    print(meals[[c for c in cols if c in meals.columns]].to_string(index=False))

    # One plot per meal: contribution of each component to absorption
    n = len(curves)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.8 * n), squeeze=False)
    colors = {"sugars": "#e74c3c", "complex carbs": "#f39c12", "fat and protein": "#8e44ad"}
    for ax, (m, comps, total) in zip(axes[:, 0], curves):
        hours = minutes / 60
        for name, (grams, theta) in comps.items():
            ax.fill_between(hours, absorption_rate(grams, theta, minutes), color=colors[name], alpha=0.25)
            ax.plot(hours, absorption_rate(grams, theta, minutes), color=colors[name], linewidth=1.5,
                    label=f"{name}: {grams:.0f} g, peak at {theta:.0f} min")
        ax.plot(hours, total, color="black", linewidth=2.2, label="total")
        ax.set_title(f"{m.get('meal', '')} {m.get('date', '')} {m.get('time', '')}: C {m['carbs_g']:.0f} g, "
                     f"F {m['fat_g']:.0f} g, P {m['protein_g']:.0f} g, Fib {m['fiber_g']:.0f} g")
        ax.set_xlabel("Hours after the start of the meal")
        ax.set_ylabel("Absorption [g/h]")
        ax.set_xlim(0, HOURS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "meal_curves.png"), dpi=120)
    print(f"\nLog updated: {args.csv}\nPlot saved in: {os.path.join(args.out, 'meal_curves.png')}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
