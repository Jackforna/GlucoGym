"""
Confronto statistico tra le curve glicemiche reali (export LibreView) e quelle del simulatore envG.

Uso:
    python compare_sim.py data/mio_export.csv
    python compare_sim.py data/mio_export.csv --isf 45 --cr 2.0 --policy ppo --model ppo_model

Serve a capire quanto il simulatore è realistico: forma della distribuzione, profilo nelle 24 ore,
velocità di salita e discesa, "memoria" della glicemia (autocorrelazione).
Attenzione: le differenze dipendono sia dal simulatore sia da chi controlla la glicemia
(tu nella realtà, l'agente o nessuno nella simulazione). Per giudicare il realismo della dinamica
contano soprattutto variazioni orarie e autocorrelazione, più del Time in Range.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

from env import Gluco_env, load_agent
from load_libre import load_libre

LAGS = range(1, 25)


def rule_policy(obs, env):
    # Strategia "da manuale", simile a come decide una persona:
    # bolo all'annuncio del pasto (carboidrati stimati / rapporto, più correzione, meno insulina attiva),
    # correzione se alta e nessun bolo da almeno 90 minuti, zucchero se bassa
    pending_carbs = obs[5] * 100
    fpu_grams = obs[4] * 50
    iob = env._iob()
    dose, sugar = 0.0, 0
    if pending_carbs > 0 and env.minutes_since_bolus > 30:
        dose = (pending_carbs + 0.3 * fpu_grams) * env.CR_factor / env.ISF + max(0, env.cgm - 120) / env.ISF - iob
    elif env.cgm > 160 and env.minutes_since_bolus > 90:
        dose = (env.cgm - 110) / env.ISF - iob
    if env.cgm < 75:
        dose, sugar = 0.0, 1
    return np.array([int(np.clip(round(dose * 2), 0, 20)), sugar])


def simulate(policy, days, seeds, isf=None, cr=None, model_path="ppo_model"):
    model = None
    if policy == "ppo":
        model = load_agent(model_path)

    def new_episode(env, seed=None):
        obs, _ = env.reset(seed=seed)
        if isf is not None:
            env.ISF, env.CR_factor = isf, cr
            obs = env.observe()
        return obs

    runs, terminations = [], 0
    for s in range(seeds):
        env = Gluco_env(randomize_patient=isf is None, episode_days=days)
        obs = new_episode(env, seed=s)
        offset = env.start_minute       # minuti assoluti, continuano anche dopo un reset
        minutes, values = [], []
        while len(values) < days * 24 * 12:
            if policy == "ppo":
                action = model.predict(obs, deterministic=True)[0]
            elif policy == "rule":
                action = rule_policy(obs, env)
            else:
                action = np.array([0, 0])
            obs, _, done, trunc, info = env.step(action)
            # Si confronta il sensore simulato con il sensore reale, un valore ogni 5 minuti
            minutes += [offset + m for m in info["minute_trace"]]
            values += info["cgm_trace"]
            if done:
                terminations += 1
            if done or trunc:
                offset = minutes[-1] + 60 + 5
                obs = new_episode(env)
                offset -= env.start_minute
        cgm = pd.Series(values, index=pd.Timestamp("2026-01-01") + pd.to_timedelta(minutes, unit="min"))
        # Stessa elaborazione dei dati reali: media oraria
        hourly = cgm.resample("1h").mean().dropna()
        runs.append(pd.DataFrame({"glucose": hourly.values, "hour": hourly.index.hour}))
    return runs, terminations


def summarize(values, changes, acf):
    g = np.asarray(values)
    return {
        "media [mg/dL]": g.mean(),
        "dev. std [mg/dL]": g.std(),
        "CV [%]": 100 * g.std() / g.mean(),
        "< 70 [%]": 100 * (g < 70).mean(),
        "70-180 [%]": 100 * ((g >= 70) & (g <= 180)).mean(),
        "> 180 [%]": 100 * (g > 180).mean(),
        "> 250 [%]": 100 * (g > 250).mean(),
        "var. oraria dev. std [mg/dL/h]": np.std(changes),
        "var. oraria 95° perc. |Δ| [mg/dL/h]": np.percentile(np.abs(changes), 95),
        "salita max in 1h [mg/dL]": np.max(changes),
        "autocorrelazione 1h": acf[0],
        "autocorrelazione 3h": acf[2],
        "autocorrelazione 6h": acf[5],
    }


def main():
    parser = argparse.ArgumentParser(description="Confronto tra glicemia reale e simulata")
    parser.add_argument("csv", help="file CSV esportato da LibreView")
    parser.add_argument("--policy", choices=["ppo", "rule", "none"], default="ppo",
                        help="chi controlla la glicemia nel simulatore: l'agente PPO, una regola da manuale o nessuno")
    parser.add_argument("--model", default="ppo_model", help="modello PPO da usare")
    parser.add_argument("--isf", type=float, help="tuo fattore di correzione in mg/dL per U (dal diabetologo)")
    parser.add_argument("--cr", type=float, help="aumento in mg/dL per grammo di carboidrati")
    parser.add_argument("--seeds", type=int, default=5, help="numero di simulazioni")
    parser.add_argument("--out", default="results/confronto", help="cartella per i risultati")
    parser.add_argument("--show", action="store_true", help="mostra i grafici oltre a salvarli")
    args = parser.parse_args()

    if (args.isf is None) != (args.cr is None):
        parser.error("--isf e --cr vanno indicati insieme")
    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    # --- Dati reali, portati allo step del simulatore (1 ora) ---
    glucose, _ = load_libre(args.csv)
    real = glucose.resample("1h").mean()
    real_changes = real.diff().dropna().values   # solo ore consecutive: i buchi restano NaN
    real_acf = [real.autocorr(lag) for lag in LAGS]
    real = real.dropna()
    days = max(7, int(np.ceil((glucose.index[-1] - glucose.index[0]).total_seconds() / 86400)))

    # --- Simulazione della stessa durata ---
    runs, terminations = simulate(args.policy, days, args.seeds, args.isf, args.cr, args.model)
    sim_values = np.concatenate([r["glucose"].values for r in runs])
    sim_changes = np.concatenate([np.diff(r["glucose"].values) for r in runs])
    sim_acf = np.mean([[r["glucose"].autocorr(lag) for lag in LAGS] for r in runs], axis=0)

    patient = f"ISF {args.isf}, CR {args.cr}" if args.isf else "pazienti casuali"
    print(f"\nSimulazione: {args.seeds} x {days} giorni, politica '{args.policy}', {patient}, "
          f"episodi chiusi per glicemia estrema: {terminations}")

    table = pd.DataFrame({
        "reale": summarize(real.values, real_changes, real_acf),
        "simulato": summarize(sim_values, sim_changes, sim_acf),
    })
    print("\n" + table.round(2).to_string())
    print(f"\nDistanza tra le distribuzioni (Wasserstein, più bassa = più simili):")
    print(f"  glicemia:          {wasserstein_distance(real.values, sim_values):.1f} mg/dL")
    print(f"  variazioni orarie: {wasserstein_distance(real_changes, sim_changes):.1f} mg/dL/h")
    table.to_csv(os.path.join(args.out, "confronto.csv"))

    # --- Grafici ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.35)

    ax = axes[0, 0]
    bins = np.arange(0, 401, 10)
    ax.hist(real.values, bins=bins, density=True, alpha=0.5, color="blue", label="Reale")
    ax.hist(sim_values, bins=bins, density=True, alpha=0.5, color="orange", label="Simulato")
    ax.axvspan(70, 180, color="green", alpha=0.08)
    ax.set_xlabel("Glicemia [mg/dL]")
    ax.set_ylabel("Densità")
    ax.set_title("Distribuzione dei valori")
    ax.legend()

    ax = axes[0, 1]
    sim_df = pd.concat(runs)
    for data, by, color, label in [(real, real.index.hour, "blue", "Reale"),
                                   (sim_df["glucose"], sim_df["hour"], "orange", "Simulato")]:
        q = data.groupby(by).quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.2)
        ax.plot(q.index, q[0.5], color=color, linewidth=2, label=f"{label} (mediana e 25-75%)")
    ax.axhspan(70, 180, color="green", alpha=0.08)
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Ora del giorno")
    ax.set_ylabel("Glicemia [mg/dL]")
    ax.set_title("Profilo nelle 24 ore")
    ax.legend()

    ax = axes[1, 0]
    bins = np.arange(-150, 151, 5)
    ax.hist(real_changes, bins=bins, density=True, alpha=0.5, color="blue", label="Reale")
    ax.hist(sim_changes, bins=bins, density=True, alpha=0.5, color="orange", label="Simulato")
    ax.set_xlabel("Variazione in 1 ora [mg/dL]")
    ax.set_ylabel("Densità")
    ax.set_title("Velocità di salita e discesa")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(list(LAGS), real_acf, "o-", color="blue", label="Reale")
    ax.plot(list(LAGS), sim_acf, "o-", color="orange", label="Simulato")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Ritardo [ore]")
    ax.set_ylabel("Autocorrelazione")
    ax.set_title("Memoria della glicemia")
    ax.legend()

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Reale vs simulato ({args.policy}, {patient})")
    fig.savefig(os.path.join(args.out, "confronto.png"), dpi=120)
    print(f"\nRisultati salvati in: {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
