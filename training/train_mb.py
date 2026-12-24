"""
Trains the PPO agent inside the learned model of the patient (model_env.py) instead of the
hand-written simulator of env.py.

This is the model-based part of the project: the agent never sees the real patient, it sees a model
built from 14 complete days of log plus 500 days of sensor history. Two things keep it honest:
    - the uncertainty penalty (MOPO) inside the environment, which removes the reward the agent would
      get by driving the patient where the model knows nothing;
    - the final evaluation, which is run in BOTH environments: in the learned model and in the
      physiological simulator of env.py, which the agent has never seen. An agent that only works in
      the model it was trained in has exploited the model, not learned the therapy.

Usage:
    python train_mb.py                          300k steps, about half an hour on a laptop
    python train_mb.py --steps 1000000 --envs 8
    python train_mb.py --eval-only ppo_mb      only the evaluation of a saved agent
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch

import argparse
import time

import numpy as np

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import MINUTES_PER_DAY, DT, Gluco_env, load_agent
from glucogym.model_env import LSTMGlucoEnv, rollout, show

# Range of virtual patients for --randomize, as a multiple of the parameters fitted to the data.
# Wide upwards on the insulin sensitivity, because the fit is biased downwards.
RANDOMIZE_ISF = (0.8, 2.5)
# Wide upwards on the carbohydrate side too, and for a reason that only appeared once the ratio was
# fitted PER MEAL. `cr` here is fitted over the whole log and comes out near 1.0 mg/dL per gram, so
# a 1.6 ceiling trained the agent on 0.8-1.6 -- while breakfast alone fits at 3.7. Asked to plan
# for that patient the policy saturated: 24.5 U with 117 g of rescue sugar, and widening
# env.CR_range did nothing because this line overwrites it.
RANDOMIZE_CR = (0.8, 4.0)


def make_env(args, seed=0):
    def build():
        if args.baseline:
            # Same patient as the learned model, so that the two agents are comparable
            env = Gluco_env(episode_days=7, reward_type=args.reward, randomize_patient=args.randomize,
                            exercise=args.exercise)
            isf, cr = patient_parameters(args)
            env.ISF, env.CR_factor = isf, cr
            if args.sugar_cost is not None:
                env.sugar_cost = args.sugar_cost
            if args.no_shield:
                env.safety_shield = False
            if args.hypo_weight is not None:
                env.hypo_weight = args.hypo_weight
            if args.shield_penalty is not None:
                env.shield_penalty = args.shield_penalty
            if args.randomize:
                # The parameters fitted to the data are uncertain: insulin and meals almost always
                # happen together in the log, so least squares cannot separate them well. Training
                # over a range of patients gives a policy that does not depend on one exact value.
                env.ISF_range = (isf * RANDOMIZE_ISF[0], isf * RANDOMIZE_ISF[1])
                env.CR_range = (cr * RANDOMIZE_CR[0], cr * RANDOMIZE_CR[1])
        else:
            env = LSTMGlucoEnv(models_dir=args.models, libre_csv=args.libre_csv, events=args.events,
                               rollout_hours=args.rollout_hours, uncertainty_lambda=args.lam,
                               reward_type=args.reward)
        env.reset(seed=seed)
        return env
    return build


def patient_parameters(args):
    """The ISF and CR fitted to the real data by finetune_residual.py."""
    import json
    from pathlib import Path
    config = json.loads((Path(args.models) / "config.json").read_text())
    return float(config.get("ISF", 40.0)), float(config.get("CR_factor", 1.6))


def evaluate(agent, args, steps):
    """The same agent in the learned model and in the simulator of env.py."""
    isf, cr = patient_parameters(args)
    if not args.exercise:
        # The learned model is trained on the log, which has no training sessions and two fewer
        # observations, so an agent that expects them cannot be run inside it
        learned = LSTMGlucoEnv(models_dir=args.models, libre_csv=args.libre_csv, events=args.events,
                               rollout_hours=args.rollout_hours, uncertainty_lambda=0.0,
                               reward_type=args.reward)
        learned.reset(seed=123)
        isf, cr = learned.ISF, learned.CR_factor
        show("learned model", rollout(learned, lambda o: agent.predict(o, deterministic=True)[0], steps))

    sim = Gluco_env(episode_days=7, reward_type=args.reward, randomize_patient=False,
                    exercise=args.exercise)
    sim.ISF, sim.CR_factor = isf, cr
    sim.reset(seed=123)
    show("simulator env.py", rollout(sim, lambda o: agent.predict(o, deterministic=True)[0], steps))


def main():
    parser = argparse.ArgumentParser(description="Trains PPO inside the learned model of the patient.")
    parser.add_argument("libre_csv", nargs="?", default=None)
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--models", default="models/residual")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--envs", type=int, default=4, help="environments in parallel")
    parser.add_argument("--rollout-hours", type=float, default=12)
    parser.add_argument("--lam", type=float, default=0.02, help="uncertainty penalty per mg/dL")
    parser.add_argument("--reward", default="shaped", choices=["shaped", "risk", "tight", "safe", "meal"])
    parser.add_argument("--out", default="ppo_mb")
    parser.add_argument("--eval-only", help="only evaluate this saved agent")
    parser.add_argument("--baseline", action="store_true",
                        help="train in the simulator of env.py instead, for comparison")
    parser.add_argument("--randomize", action="store_true",
                        help="with --baseline: a different virtual patient at every episode, "
                             "around the parameters fitted to the data")
    parser.add_argument("--eval-days", type=float, default=30)
    parser.add_argument("--ent-coef", type=float, default=0.0,
                        help="PPO entropy bonus (default 0). 0.005-0.02 stops the policy from "
                             "collapsing onto a couple of doses")
    parser.add_argument("--sugar-cost", type=float, default=None,
                        help="reward cost of each 15 g rescue (default 0.5; 0 makes sugar free, "
                             "which lets the agent overdose and rescue its way to a perfect score)")
    parser.add_argument("--no-shield", action="store_true",
                        help="train without the safety shield, so the agent lives with the doses it "
                             "asks for instead of having them corrected")
    parser.add_argument("--hypo-weight", type=float, default=None,
                        help="with --reward safe: penalty per mg/dL below 70 per hour (default 0.6; "
                             "0.2 is the old asymmetric value)")
    parser.add_argument("--shield-penalty", type=float, default=None,
                        help="reward penalty each time the safety shield has to change the action "
                             "(env.py default 0.5). Raising it forces the agent to find the dose "
                             "itself instead of asking for the maximum and letting the shield cut it")
    parser.add_argument("--exercise", action="store_true",
                        help="env.py with training sessions (two more observations: agents trained "
                             "without it cannot be loaded)")
    args = parser.parse_args()
    if args.exercise and not args.baseline:
        raise SystemExit("--exercise needs --baseline: the learned model is trained on the log, "
                         "which contains no training sessions.")
    if args.libre_csv is None:
        from data_io.load_libre import GLUCOSE_FILE
        args.libre_csv = GLUCOSE_FILE

    steps_eval = int(args.eval_days * MINUTES_PER_DAY / DT)
    if args.eval_only:
        agent = load_agent(args.eval_only, LSTMGlucoEnv(models_dir=args.models, libre_csv=args.libre_csv,
                                                        events=args.events))
        print(f"--- {args.eval_days:g} simulated days ---")
        evaluate(agent, args, steps_eval)
        return

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    # SubprocVecEnv would reload the data and the models in every process: with few environments
    # DummyVecEnv is faster, because the forecast of the ensemble is the slow part anyway
    vec_cls = DummyVecEnv if args.envs <= 4 else SubprocVecEnv
    venv = vec_cls([make_env(args, seed=i) for i in range(args.envs)])

    # gamma: with decisions every 5 to 60 minutes, 0.995 keeps about 3 hours of look-ahead,
    # which is roughly how long insulin acts
    # ent_coef: with the default 0 the policy collapses onto two or three doses out of the 41 it
    # could choose (agent_backtest.py prints which ones it actually uses). A small entropy bonus
    # keeps it exploring the half units in between.
    model = PPO("MlpPolicy", venv, verbose=1, seed=0, gamma=0.995, n_steps=512, batch_size=256,
                ent_coef=args.ent_coef)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    dt = time.time() - t0
    model.save(args.out)
    print(f"\nTrained in {dt / 60:.1f} minutes ({args.steps / max(dt, 1e-9):.0f} decisions per second), "
          f"saved in {args.out}.zip")

    print(f"\n--- {args.eval_days:g} simulated days ---")
    evaluate(model, args, steps_eval)
    if not args.exercise:
        # Which of the two lines is the held-out one depends on where the training happened, and
        # this message used to claim the second one either way. With --baseline the agent is trained
        # IN env.py, so the simulator line is its score at home and the learned model is the test;
        # without it the agent is trained in the learned model and the roles are the other way round.
        held_out = "first" if args.baseline else "second"
        trained_in = "the simulator env.py" if args.baseline else "the learned model"
        print(f"\nThe {held_out} line is the real test: the agent was trained in {trained_in}, "
              f"so only the other environment is one it has never seen.")


if __name__ == "__main__":
    main()
