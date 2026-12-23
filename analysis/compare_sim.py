"""
Statistical comparison between real glucose curves (LibreView export) and those of the simulator (env.py).

Usage:
    python compare_sim.py data/my_export.csv
    python compare_sim.py data/my_export.csv --isf 45 --cr 2.0 --policy ppo --model ppo_model

Used to check how realistic the simulator is: shape of the distribution, 24-hour profile,
rise and fall speed, "memory" of glucose (autocorrelation).
Note: differences depend both on the simulator and on who controls glucose
(the patient in reality, the agent or nobody in the simulation). To judge how realistic the dynamics are,
hourly changes and autocorrelation matter more than Time in Range.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import Gluco_env, load_agent
from data_io.load_libre import load_libre

LAGS = range(1, 25)


def rule_policy(obs, env):
    # "Textbook" strategy, similar to how a person decides:
    # bolus when the meal is announced (estimated carbs / ratio, plus correction, minus insulin on board),
    # correction if high and no bolus for at least 90 minutes, sugar if low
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
        offset = env.start_minute       # absolute minutes, they keep going after a reset
        minutes, values = [], []
        while len(values) < days * 24 * 12:
            if policy == "ppo":
                action = model.predict(obs, deterministic=True)[0]
            elif policy == "rule":
                action = rule_policy(obs, env)
            else:
                action = np.array([0, 0])
            obs, _, done, trunc, info = env.step(action)
            # Compare the simulated sensor with the real sensor, one value every 5 minutes
            minutes += [offset + m for m in info["minute_trace"]]
            values += info["cgm_trace"]
            if done:
                terminations += 1
            if done or trunc:
                offset = minutes[-1] + 60 + 5
                obs = new_episode(env)
                offset -= env.start_minute
        cgm = pd.Series(values, index=pd.Timestamp("2026-01-01") + pd.to_timedelta(minutes, unit="min"))
        # Same processing as the real data: hourly mean
        hourly = cgm.resample("1h").mean().dropna()
        runs.append(pd.DataFrame({"glucose": hourly.values, "hour": hourly.index.hour}))
    return runs, terminations


def summarize(values, changes, acf):
    g = np.asarray(values)
    return {
        "mean [mg/dL]": g.mean(),
        "std dev [mg/dL]": g.std(),
        "CV [%]": 100 * g.std() / g.mean(),
        "< 70 [%]": 100 * (g < 70).mean(),
        "70-180 [%]": 100 * ((g >= 70) & (g <= 180)).mean(),
        "> 180 [%]": 100 * (g > 180).mean(),
        "> 250 [%]": 100 * (g > 250).mean(),
        "hourly change std dev [mg/dL/h]": np.std(changes),
        "hourly change 95th perc. |Δ| [mg/dL/h]": np.percentile(np.abs(changes), 95),
        "max rise in 1h [mg/dL]": np.max(changes),
        "autocorrelation 1h": acf[0],
        "autocorrelation 3h": acf[2],
        "autocorrelation 6h": acf[5],
    }


def main():
    parser = argparse.ArgumentParser(description="Comparison between real and simulated glucose")
    parser.add_argument("csv", help="CSV file exported from LibreView")
    parser.add_argument("--policy", choices=["ppo", "rule", "none"], default="ppo",
                        help="who controls glucose in the simulator: the PPO agent, a textbook rule or nobody")
    parser.add_argument("--model", default="ppo_model", help="PPO model to use")
    parser.add_argument("--isf", type=float, help="your correction factor in mg/dL per U (from your diabetologist)")
    parser.add_argument("--cr", type=float, help="rise in mg/dL per gram of carbohydrates")
    parser.add_argument("--seeds", type=int, default=5, help="number of simulations")
    parser.add_argument("--out", default="results/comparison", help="output folder for the results")
    parser.add_argument("--show", action="store_true", help="show the plots as well as saving them")
    args = parser.parse_args()

    if (args.isf is None) != (args.cr is None):
        parser.error("--isf and --cr must be given together")
    if not args.show:
        matplotlib.use("Agg")
    os.makedirs(args.out, exist_ok=True)

    # --- Real data, resampled to the comparison step (1 hour) ---
    glucose, _ = load_libre(args.csv)
    real = glucose.resample("1h").mean()
    real_changes = real.diff().dropna().values   # consecutive hours only: gaps stay NaN
    real_acf = [real.autocorr(lag) for lag in LAGS]
    real = real.dropna()
    days = max(7, int(np.ceil((glucose.index[-1] - glucose.index[0]).total_seconds() / 86400)))

    # --- Simulation of the same length ---
    runs, terminations = simulate(args.policy, days, args.seeds, args.isf, args.cr, args.model)
    sim_values = np.concatenate([r["glucose"].values for r in runs])
    sim_changes = np.concatenate([np.diff(r["glucose"].values) for r in runs])
    sim_acf = np.mean([[r["glucose"].autocorr(lag) for lag in LAGS] for r in runs], axis=0)

    patient = f"ISF {args.isf}, CR {args.cr}" if args.isf else "random patients"
    print(f"\nSimulation: {args.seeds} x {days} days, policy '{args.policy}', {patient}, "
          f"episodes ended by extreme glucose: {terminations}")

    table = pd.DataFrame({
        "real": summarize(real.values, real_changes, real_acf),
        "simulated": summarize(sim_values, sim_changes, sim_acf),
    })
    print("\n" + table.round(2).to_string())
    print(f"\nDistance between the distributions (Wasserstein, lower = more similar):")
    print(f"  glucose:           {wasserstein_distance(real.values, sim_values):.1f} mg/dL")
    print(f"  hourly changes:    {wasserstein_distance(real_changes, sim_changes):.1f} mg/dL/h")
    table.to_csv(os.path.join(args.out, "comparison.csv"))

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.35)

    ax = axes[0, 0]
    bins = np.arange(0, 401, 10)
    ax.hist(real.values, bins=bins, density=True, alpha=0.5, color="blue", label="Real")
    ax.hist(sim_values, bins=bins, density=True, alpha=0.5, color="orange", label="Simulated")
    ax.axvspan(70, 180, color="green", alpha=0.08)
    ax.set_xlabel("Glucose [mg/dL]")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of values")
    ax.legend()

    ax = axes[0, 1]
    sim_df = pd.concat(runs)
    for data, by, color, label in [(real, real.index.hour, "blue", "Real"),
                                   (sim_df["glucose"], sim_df["hour"], "orange", "Simulated")]:
        q = data.groupby(by).quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.2)
        ax.plot(q.index, q[0.5], color=color, linewidth=2, label=f"{label} (median and 25-75%)")
    ax.axhspan(70, 180, color="green", alpha=0.08)
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Glucose [mg/dL]")
    ax.set_title("24-hour profile")
    ax.legend()

    ax = axes[1, 0]
    bins = np.arange(-150, 151, 5)
    ax.hist(real_changes, bins=bins, density=True, alpha=0.5, color="blue", label="Real")
    ax.hist(sim_changes, bins=bins, density=True, alpha=0.5, color="orange", label="Simulated")
    ax.set_xlabel("Change in 1 hour [mg/dL]")
    ax.set_ylabel("Density")
    ax.set_title("Rise and fall speed")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(list(LAGS), real_acf, "o-", color="blue", label="Real")
    ax.plot(list(LAGS), sim_acf, "o-", color="orange", label="Simulated")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Lag [hours]")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Glucose memory")
    ax.legend()

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Real vs simulated ({args.policy}, {patient})")
    fig.savefig(os.path.join(args.out, "comparison.png"), dpi=120)
    print(f"\nResults saved in: {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
