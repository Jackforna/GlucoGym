"""
A saved agent run for a long stretch, with the glucose curve and the time-in-range bars.

Read the patient line before the bars. This script does NOT test the agent on the person the agent
was trained for: unless `--isf` and `--cr` are given it draws a RANDOM patient out of the ranges in
env.py, and an agent is only as good as the patients it was trained on. The size of that effect is
not a detail. One agent, one ISF, only the patient's carbohydrate sensitivity moved:

    CR 1.04 (47.9 g/U)   TIR 86.8%   >220  0.0%
    CR 1.67 (29.8 g/U)   TIR 89.3%   >220  1.6%
    CR 2.42 (20.6 g/U)   TIR 81.1%   >220 10.8%
    CR 3.50 (14.2 g/U)   TIR 24.1%   >220 70.7%      <- the agent has left what it knows

The last line is not a broken agent. It is an agent that was never shown a patient whose meals hit
that hard, under-dosing every one of them: the giveaway is time above 220 with no hypoglycaemia at
all. If the bars look like that, check the patient before blaming the training.

Two more things that used to make this script misleading, both fixed here: it loaded one hardcoded
agent whatever you thought you were testing, and the random patient depends on `env.CR_range`, so
widening that range in env.py silently changes which patient a given seed draws. The patient is now
printed, and can be pinned.
"""

import argparse

import numpy as np
if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import Gluco_env, load_agent

parser = argparse.ArgumentParser(description="Runs a saved agent and shows its time in range.")
parser.add_argument("agent", nargs="?", default="ppo_model",
                    help="the saved agent to test, without .zip (default ppo_model)")
parser.add_argument("--days", type=float, default=90, help="simulated days (default 90)")
parser.add_argument("--seed", type=int, default=42, help="seed of the random patient (default 42)")
parser.add_argument("--isf", type=float, default=None,
                    help="pin the patient's ISF instead of drawing one at random")
parser.add_argument("--cr", type=float, default=None,
                    help="pin the patient's CR_factor, mg/dL per gram (use with --isf)")
parser.add_argument("--no-plot", action="store_true", help="numbers only, no windows")
args = parser.parse_args()
if (args.isf is None) != (args.cr is None):
    parser.error("--isf and --cr go together: a patient is the pair, not one of the two")

model = load_agent(args.agent)        # works with any numpy version

env_test = Gluco_env(episode_days=90)
obs, _ = env_test.reset(seed=args.seed)
if args.isf is not None:
    env_test.ISF, env_test.CR_factor = args.isf, args.cr
env_test.randomize_patient = False    # on reset, keep the same patient
source = "pinned" if args.isf is not None else f"drawn at random from env.py, seed {args.seed}"
print(f"Agent:   {args.agent}")
print(f"Patient: ISF {env_test.ISF:.1f} mg/dL per U, CR {env_test.CR_factor:.2f} mg/dL per g "
      f"({env_test.ISF / env_test.CR_factor:.1f} g per U) -- {source}")

print(f"\n--- {args.days:.0f}-day test ---")

steps = int(args.days * 24 * 12)
glucose_history = []
ranges = [0, 0, 0, 0, 0]
decisions = 0
insulin = sugar = 0.0

# Decisions have variable intervals: glucose is read from the 5-minute trace of each step
while len(glucose_history) < steps:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, trunc, info = env_test.step(action)
    decisions += 1
    insulin += info["insulin"]
    sugar += info["sugar"]
    if done or trunc:
        obs, _ = env_test.reset()
        if args.isf is not None:
            env_test.ISF, env_test.CR_factor = args.isf, args.cr

    for gluco in info['glucose_trace']:
        if gluco < 55:
            ranges[0] += 1
        elif gluco < 70:
            ranges[1] += 1
        elif gluco < 180:
            ranges[2] += 1
        elif gluco < 220:
            ranges[3] += 1
        else:
            ranges[4] += 1
        glucose_history.append(gluco)

days = len(glucose_history) * 5 / (24 * 60)
print(f"Agent decisions: {decisions} (one every {days * 24 * 60 / decisions:.0f} minutes on average)")
print(f"Insulin {insulin / days:.1f} U/day, rescue sugar {sugar / days:.0f} g/day")

total_steps = sum(ranges)
percentages = [(val / total_steps) * 100 for val in ranges]
print(f"TIR {percentages[2]:.1f}%   <70 {percentages[0] + percentages[1]:.1f}%   "
      f">220 {percentages[4]:.1f}%   mean {np.mean(glucose_history):.0f} mg/dL")
# Running high with no lows at all is the signature of an agent dosing for a patient it was never
# shown, not of an agent that dares too little. See the table at the top of the file.
if percentages[4] > 25 and percentages[0] + percentages[1] < 1:
    print("\nWARNING: a lot of time above 220 and essentially no hypoglycaemia. That is what an\n"
          "agent looks like on a patient outside the range it was trained on: check the patient\n"
          "line above against the ranges the agent was trained with, before reading these bars\n"
          "as a verdict on the training.")

if args.no_plot:
    print("\nTest completed.")
    raise SystemExit

import matplotlib.pyplot as plt

fig1 = plt.figure(figsize=(14, 10))
plt.plot(np.arange(len(glucose_history)) * 5 / 60, glucose_history, color='blue', linewidth=1, label="Glucose")
plt.ylim(0, 400)  # Y-axis limits
plt.axhspan(70, 180, color="green", alpha=0.15)  # Green zone (70-180 mg/dL)
plt.axhline(70, color="red", linestyle="--", linewidth=1)
plt.axhline(250, color="red", linestyle="--", linewidth=1)  # Red dashed lines for hypo/hyper
plt.xlabel("Time (hours)")  # one point every 5 minutes
plt.ylabel("Glucose [mg/dL]")
plt.title(f"Glucose Levels Over Time - {args.agent}")
plt.grid(True, alpha=0.3)
plt.legend()

labels = ['Very Low\n(<55)', 'Low\n(55-70)', 'In Range\n(70-180)', 'High\n(180-220)', 'Very High\n(>220)']
colors = ['#8b0000', '#ff4500', '#2ecc71', '#f39c12', '#e74c3c']   # standard diabetes colours

fig2 = plt.figure(figsize=(10, 6))
bars = plt.bar(labels, percentages, color=colors, edgecolor='black', alpha=0.8)
for bar in bars:                       # the percentages above the bars
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2., height + 1,
             f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.title(f"Time in Range - {args.agent}, {days:.0f} days, "
          f"ISF {env_test.ISF:.0f} / CR {env_test.CR_factor:.2f}", fontsize=13)
plt.ylabel('Percentage of time (%)')
plt.ylim(0, max(percentages) + 15)     # extra space for the labels
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

print("\nTest completed.")
