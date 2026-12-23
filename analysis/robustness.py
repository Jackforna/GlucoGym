"""
How much does the agent depend on the patient it was trained on?

The insulin sensitivity fitted to the real data (ISF, mg/dL per unit) is the most uncertain number
in the whole project: in the log a bolus is almost always followed by a meal, so least squares
cannot separate "insulin lowers" from "the meal raises" and shrinks both effects. An agent that
only works at one value of ISF would be useless in practice, because nobody knows that value
exactly, and it also changes with illness, sleep and exercise.

This script evaluates the saved agents in the simulator of env.py across a range of patients, from
very insulin-resistant to very sensitive, and prints the time in range for each. The carbohydrate
ratio is kept at the same grams per unit, so the only thing that changes is the sensitivity.

Usage:
    python robustness.py
    python robustness.py --agents ppo_sim ppo_sim_rand --days 15
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch

import argparse

import numpy as np

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import MINUTES_PER_DAY, DT, Gluco_env, load_agent
from glucogym.model_env import rollout

GRAMS_PER_UNIT = 20.0        # carbohydrate ratio kept fixed: only the sensitivity changes


def gmi(mean_glucose):
    """
    Glucose Management Indicator: the HbA1c that corresponds to a mean sensor glucose
    (Bergenstal et al. 2018, the formula the Libre report itself uses).
    It is an estimate of the laboratory HbA1c, not a measurement of it.
    """
    return 3.31 + 0.02392 * mean_glucose


def main():
    parser = argparse.ArgumentParser(description="Evaluates the agents on patients with different insulin sensitivity.")
    parser.add_argument("--agents", nargs="+", default=["ppo_sim", "ppo_sim_rand"])
    parser.add_argument("--isf", nargs="+", type=float, default=[16, 20, 30, 40, 50, 60])
    parser.add_argument("--days", type=float, default=15)
    parser.add_argument("--cr", type=float,
                        help="keep this effect per gram of carbohydrate fixed, so that only the "
                             "sensitivity changes; by default it follows ISF to keep the grams per unit")
    parser.add_argument("--reward", default="shaped", choices=["shaped", "risk", "tight"])
    args = parser.parse_args()

    steps = int(args.days * MINUTES_PER_DAY / DT)
    env = Gluco_env(episode_days=7, reward_type=args.reward, randomize_patient=False)
    results = {}
    for name in args.agents:
        agent = load_agent(name, env)
        row = []
        for isf in args.isf:
            env.ISF = isf
            env.CR_factor = args.cr if args.cr else isf / GRAMS_PER_UNIT
            env.reset(seed=123)          # same meals for every patient, so the comparison is fair
            r = rollout(env, lambda o: agent.predict(o, deterministic=True)[0], steps)
            row.append(r)
            print(f"  {name:<14} ISF {isf:4.0f}  TIR {r['tir']:5.1f}%  <70 {r['below70']:4.1f}%  "
                  f"<54 {r['below54']:4.1f}%  >180 {r['above180']:5.1f}%  mean {r['mean']:5.1f}  "
                  f"GMI {gmi(r['mean']):4.1f}%  insulin {r['insulin_day']:4.1f} U/day")
        results[name] = row

    print(f"\nTime in range (70-180) over {args.days:g} simulated days")
    print(f"{'ISF (mg/dL per U)':<22}" + "".join(f"{i:>9.0f}" for i in args.isf))
    for name, row in results.items():
        print(f"{name:<22}" + "".join(f"{r['tir']:>8.1f}%" for r in row))
    print(f"\n{'Time below 70':<22}")
    for name, row in results.items():
        print(f"{name:<22}" + "".join(f"{r['below70']:>8.1f}%" for r in row))
    print(f"\n{'Estimated HbA1c (GMI)':<22}")
    for name, row in results.items():
        print(f"{name:<22}" + "".join(f"{gmi(r['mean']):>8.1f}%" for r in row))
    print("\nA patient the agent was not trained on is the real test of the therapy it learned.")


if __name__ == "__main__":
    main()
