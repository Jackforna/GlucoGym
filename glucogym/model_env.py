"""
Gymnasium environment whose dynamics are the fine-tuned LSTM ensemble instead of the equations of env.py.

env.py simulates a virtual patient with equations chosen by hand (insulin curve, carbohydrate
absorption, drift, dawn phenomenon). This environment keeps everything that does not concern the
glucose dynamics - actions, safety shield, reward, observations, meal generation - and replaces only
the line that computes the new glucose with the forecast of the 5 models trained on the real data
(pretrain.py + finetune.py). It is therefore a model-based environment: the agent is trained inside a
learned model of this patient, not inside a generic simulator.

The learned model is only reliable where the data was. Two mechanisms keep the agent inside that
region, as in MOPO (Model-based Offline Policy Optimization, Yu et al. 2020):
    - the disagreement between the 5 models, calibrated with spread_scale, is an estimate of the
      error in mg/dL: it is subtracted from the reward (uncertainty_lambda), so a policy that drives
      the patient where the model knows nothing is not rewarded for it;
    - above max_uncertainty mg/dL the episode is truncated: beyond that the forecast is invented.
Episodes are short (rollout_hours) and start from a real 6-hour window of the log, so each rollout
begins from a state the patient really was in.

Differences from env.py that are worth knowing:
    - the models forecast the SENSOR, so here glucose and sensor are the same thing and there is no
      separate sensor noise; the sensor floor of the Libre is 40 mg/dL, so severe hypoglycaemia is
      flattened at 40 and the "clinical death" of env.py never happens;
    - the patient is only one, the one in the data: randomize_patient is off, and ISF and CR are
      used only by the shield and by the observation, not by the dynamics;
    - therapy="pump" is not supported: the data comes from pens.

Usage:
    python model_env.py                       check the environment and a random-policy rollout
    python model_env.py --agent ppo_model_best    evaluate a saved agent inside the learned model
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium import spaces

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import DT, MINUTES_PER_DAY, Gluco_env, absorbed_fraction, insulin_on_board
from training.finetune import EVENT_FEATURES, event_table
from data_io.load_garmin import GARMIN_DIR, GARMIN_FEATURES, garmin_features
from data_io.load_libre import GLUCOSE_FILE, load_libre
from data_io.dataset import load_events
from training.pretrain import FEATURES as SENSOR_FEATURES, GlucoseLSTM, HISTORY_H, HORIZON_H, SCALE

HISTORY_STEPS = HISTORY_H * 60 // DT      # 72 steps = 6 hours of history, the model input
HORIZON_STEPS = HORIZON_H * 60 // DT      # 24 steps = 2 hours, what the model forecasts at once
FEATURE_COLS = SENSOR_FEATURES + list(EVENT_FEATURES)
EVENT_SCALES = np.array(list(EVENT_FEATURES.values()), dtype=np.float32)
EVENT_LOOKBACK_H = 24                     # how far back events are read to rebuild IOB and COB at the start


def scale_rows(raw, scales=EVENT_SCALES):
    """Raw feature rows -> model input, with the same scaling as finetune.make_windows."""
    x = np.asarray(raw, dtype=np.float32).copy()
    x[:, 0] = (x[:, 0] - 120.0) / SCALE
    x[:, 1] = x[:, 1] / 10.0
    x[:, 4:] = x[:, 4:] / np.asarray(scales, dtype=np.float32)
    return x


def load_ensemble(models_dir="models/finetune", device="cpu"):
    """The 5 fine-tuned models and their configuration."""
    d = Path(models_dir)
    config = json.loads((d / "config.json").read_text())
    cols = config["features"]
    known = SENSOR_FEATURES + list(EVENT_FEATURES) + list(GARMIN_FEATURES)
    if cols[:len(FEATURE_COLS)] != FEATURE_COLS or any(c not in known for c in cols):
        raise SystemExit(f"The models in {d} were trained with other features: run finetune.py again.")
    models = []
    for f in sorted(d.glob("lstm_seed*.pt")):
        model = GlucoseLSTM(n_features=len(cols))
        model.load_state_dict(torch.load(f, map_location="cpu"))
        model.eval().to(device)
        models.append(model)
    if not models:
        raise SystemExit(f"No model found in {d}: run pretrain.py and then finetune.py.")
    return models, config


_WINDOW_CACHE = {}


def load_start_windows(libre_csv=GLUCOSE_FILE, events="data/events.csv",
                       feature_cols=None, garmin_folder=GARMIN_DIR):
    """Real 6-hour windows the episodes can start from, and the event log."""
    feature_cols = list(feature_cols or FEATURE_COLS)
    key = (libre_csv, events, tuple(feature_cols), garmin_folder)
    if key not in _WINDOW_CACHE:
        glucose, _ = load_libre(libre_csv)
        ev = load_events(events)
        df, complete = event_table(glucose, ev)
        # Models trained with --garmin want the watch columns in the history too
        wanted = [c for c in feature_cols if c in GARMIN_FEATURES]
        if wanted:
            gf = garmin_features(df.index, garmin_folder)
            for c in wanted:
                df[c] = gf[c].to_numpy(dtype=np.float32)
        raw = df[feature_cols].to_numpy(dtype=np.float32)
        ok = np.isfinite(raw).all(axis=1) & df["usable"].to_numpy()
        # A window can start where the previous HISTORY_STEPS rows are all usable
        bad = np.concatenate([[0], np.cumsum(~ok)])
        ends = np.arange(HISTORY_STEPS - 1, len(df))
        ends = ends[bad[ends + 1] - bad[ends + 1 - HISTORY_STEPS] == 0]
        if len(ends) == 0:
            raise SystemExit("No complete 6-hour window in the log: log more complete days.")
        _WINDOW_CACHE[key] = (df.index, raw, ends, ev, len(complete))
    return _WINDOW_CACHE[key]


class LSTMGlucoEnv(Gluco_env):
    """env.py with the glucose dynamics replaced by the fine-tuned LSTM ensemble."""

    def __init__(self, models_dir="models/residual", libre_csv=GLUCOSE_FILE, events="data/events.csv",
                 rollout_hours=12, uncertainty_lambda=0.02, max_uncertainty=80.0,
                 basal_U=11.0, ISF=40.0, CR_factor=1.6, device="cpu",
                 garmin=None, garmin_folder=GARMIN_DIR, **kwargs):
        kwargs.setdefault("randomize_patient", False)
        if kwargs.get("therapy", "pen") != "pen":
            raise ValueError("Only therapy='pen' is supported: the data comes from insulin pens.")
        super().__init__(**kwargs)

        self.models, self.model_config = load_ensemble(models_dir, device)
        self.feature_cols = list(self.model_config["features"])
        self.scales = np.array([self.model_config["event_scales"][c] for c in self.feature_cols[4:]],
                               dtype=np.float32)
        # Watch columns, when the models were trained with --garmin. The simulated patient has no
        # watch, so each one is held at the median of the logged days: a plain day, neither a rest
        # day nor one after a hard session. Pass garmin={"training_load": 1.5} to try another one.
        self._garmin_cols = [c for c in self.feature_cols if c in GARMIN_FEATURES]
        defaults = dict(self.model_config.get("garmin_defaults") or {})
        defaults.update(garmin or {})
        self._garmin_row = np.array([float(defaults.get(c, 0.0)) for c in self._garmin_cols],
                                    dtype=np.float32)
        self.times, self.raw_rows, self.window_ends, self.events_df, self.n_complete = \
            load_start_windows(libre_csv, events, self.feature_cols, garmin_folder)
        self.device = device
        # Calibrated on validation in finetune.py: spread * spread_scale = error in forecast units
        self.spread_scale = np.asarray(self.model_config["spread_scale"], dtype=np.float32)

        self.episode_minutes = int(rollout_hours * 60)
        self.uncertainty_lambda = uncertainty_lambda   # reward per hour subtracted per mg/dL of uncertainty
        self.max_uncertainty = max_uncertainty         # mg/dL: beyond this the episode is truncated
        self.basal_U = basal_U                         # Toujeo injected around midnight, as in the log

        # Hybrid model (finetune_residual.py): the physiology of env.py gives the response to insulin
        # and carbohydrates, the models only correct its error. Without it the models trained on 14
        # days ignore insulin almost completely, and the agent would learn that insulin does nothing.
        self.residual = self.model_config.get("model") == "residual"
        if self.residual:
            # Fitted to the real data, and used here for the physiology, the shield and the observation
            self.ISF = float(self.model_config["ISF"])
            self.CR_factor = float(self.model_config["CR_factor"])
            self.insulin_peak = float(self.model_config.get("insulin_peak", self.insulin_peak))
        else:
            # The patient is the one in the data: these two are then used by the shield and the
            # observation only. CR_factor 1.6 with ISF 40 is about 25 g of carbohydrates per unit.
            self.ISF, self.CR_factor = ISF, CR_factor
        # The models forecast the sensor, so here sensor and glucose are the same signal
        self.sensor_noise_sd = 0.0

        self._hist = np.zeros((HISTORY_STEPS, len(self.feature_cols)), dtype=np.float32)
        self._reset_model_state()

    # ------------------------------------------------------------------
    # Reset: the episode starts from a real window of the log
    # ------------------------------------------------------------------

    def _reset_model_state(self):
        self._plan = np.zeros(0, dtype=np.float32)   # glucose forecast still to be used
        self._unc = np.zeros(0, dtype=np.float32)    # its calibrated uncertainty, mg/dL
        self._k = 0
        self._dirty = True                           # True when something happened and the forecast must be redone
        self._step_meal = np.zeros(3, dtype=np.float32)   # carbohydrates, protein, fat of a meal started now
        self._step_long = 0.0                        # basal injected in this step
        self._penalty = 0.0
        self._u_last = 0.0
        self._too_uncertain = False
        self._cgm0 = 0.0                             # glucose when the forecast was made (hybrid model)
        self._phys_cum = 0.0                         # mg/dL the physiology expects since then

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._reset_model_state()

        # A real window, taken at random among the usable ones.
        # options={"window_end": i} forces one, to repeat the same start twice (response test).
        end = int((options or {}).get("window_end") or self.np_random.choice(self.window_ends))
        t0 = self.times[end]
        raw = self.raw_rows[end + 1 - HISTORY_STEPS:end + 1]
        self._hist[:] = scale_rows(raw, self.scales)
        self.cgm = self.gluco_level = float(raw[-1, 0])
        self.cgm_history = [float(v) for v in raw[-4:, 0]]
        self.sensor_error = 0.0

        # Time of day of the start: the meals of the episode are generated from here
        self.start_minute = int(t0.hour * 60 + t0.minute)
        self.meals = self._generate_meals(self.episode_minutes // MINUTES_PER_DAY + 2)
        self.next_meal_idx = 0

        # Insulin and meals of the previous hours, so that IOB and COB start from the real value
        self._install_past_events(t0)
        self.next_interval = self._sample_interval()
        return self._get_obs(), {"start": str(t0), "start_cgm": self.cgm}

    def _install_past_events(self, t0):
        """Rebuilds active boluses and carbohydrates from the real events before t0."""
        ev = self.events_df
        window = ev[(ev["timestamp"] <= t0) & (ev["timestamp"] > t0 - pd.Timedelta(hours=EVENT_LOOKBACK_H))]
        for _, e in window.iterrows():
            age = (t0 - e["timestamp"]).total_seconds() / 60.0
            if e["type"] == "bolus" and age < 360:
                self.active_boluses.append({"dose": float(e["insulin_U"]), "age": age})
            elif e["type"] == "sugar":
                self.active_carbs.append(dict(grams=float(np.nan_to_num(e["carbs_g"])),
                                              est_grams=float(np.nan_to_num(e["carbs_g"])),
                                              theta=self.theta_rescue, age=age, kind="carbs"))
            elif e["type"] == "meal":
                macro = [float(np.nan_to_num(e[c])) for c in
                         ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")]
                for _, grams, theta, kind in self.meal_components(*macro):
                    self.active_carbs.append(dict(grams=grams, est_grams=grams, theta=theta,
                                                  age=age, kind=kind))
                if age < 720:
                    self.recent_fat.append(dict(grams=macro[3], age=age))
        # Same pruning as env.py, so IOB and COB match the values the models were trained with
        self.active_carbs = [c for c in self.active_carbs
                             if absorbed_fraction(c["age"], c["theta"]) < 0.995]
        boluses = window[window["type"] == "bolus"]
        self.minutes_since_bolus = min(240.0, (t0 - boluses["timestamp"].max()).total_seconds() / 60.0) \
            if len(boluses) else 240.0
        sugars = window[window["type"] == "sugar"]
        self.minutes_since_sugar = min(240.0, (t0 - sugars["timestamp"].max()).total_seconds() / 60.0) \
            if len(sugars) else 240.0

    # ------------------------------------------------------------------
    # Dynamics: the forecast of the ensemble replaces the equations
    # ------------------------------------------------------------------

    def _start_meal(self, m):
        # The macronutrients of the meal are an input of the model in the step where it starts
        self._step_meal += np.array([m["carbs"], m["protein"], m["fat"]], dtype=np.float32)
        self._dirty = True
        super()._start_meal(m)

    def _feature_row(self, now):
        """The model's input row for the current step, with the same definitions as dataset.py."""
        # Insulin and sugar given in this step: they are the ones just added, with age 0
        rapid = sum(b["dose"] for b in self.active_boluses if b["age"] == 0.0)
        sugar = sum(c["grams"] for c in self.active_carbs
                    if c["age"] == 0.0 and c["theta"] == self.theta_rescue)
        if rapid or sugar:
            self._dirty = True
        angle = 2 * np.pi * ((now % MINUTES_PER_DAY) / 60.0) / 24
        row = np.array([
            self.cgm,
            self.cgm_history[-1] - self.cgm_history[-2],     # change over the last 5 minutes
            np.sin(angle), np.cos(angle),
            rapid, self._step_long, sugar,
            self._step_meal[0], self._step_meal[1], self._step_meal[2],
            self._iob(),                                      # includes the bolus of this step, as in dataset.py
            self._cob("carbs"), self._cob("fpu"),
            0.0,                                              # illness: the virtual patient is healthy
        ], dtype=np.float32)
        if len(self._garmin_row):
            row = np.concatenate([row, self._garmin_row])
        self._step_meal[:] = 0.0
        self._step_long = 0.0
        return row

    def _replan(self):
        """
        Forecast of the next 2 hours and its calibrated uncertainty, in mg/dL.
        With the hybrid model the output is only the correction: the response to insulin and
        carbohydrates is added step by step in _physiology_5min, so that a meal or a bolus that
        happens inside the 2 hours is taken into account right away.
        """
        x = torch.from_numpy(self._hist[None])
        with torch.inference_mode():
            preds = np.stack([m(x.to(self.device)).cpu().numpy()[0] for m in self.models])
        self._plan = preds.mean(axis=0) * SCALE
        if not self.residual:
            self._plan = self._plan + self.cgm
        self._unc = preds.std(axis=0) * SCALE * self.spread_scale
        self._cgm0 = self.cgm
        self._phys_cum = 0.0
        self._k = 0
        self._dirty = False

    def _physiology_5min(self):
        """Change in mg/dL that the physiology of env.py expects over the next 5 minutes."""
        drop = 0.0
        if self.active_boluses:
            doses = np.array([b["dose"] for b in self.active_boluses])
            ages = np.array([b["age"] for b in self.active_boluses])
            frac = insulin_on_board(ages, self.insulin_peak) - insulin_on_board(ages + DT, self.insulin_peak)
            drop = float(np.dot(doses, frac)) * self.ISF
        rise = sum(c["grams"] * self.CR_factor
                   * (absorbed_fraction(c["age"] + DT, c["theta"]) - absorbed_fraction(c["age"], c["theta"]))
                   for c in self.active_carbs)
        return rise - drop

    def _simulate_5min(self):
        """Advances 5 minutes. Same bookkeeping as env.py, but the new glucose comes from the models."""
        event = False
        now = self._now()

        # 1. Meals: announcement and start (as in env.py)
        for m in self.meals[self.next_meal_idx:]:
            if m["announce"] > now:
                break
            if m["announce"] == now:
                event = True
            if m["time"] <= now and not m["started"]:
                self._start_meal(m)
                event = True
        while self.next_meal_idx < len(self.meals) and self.meals[self.next_meal_idx]["started"]:
            self.next_meal_idx += 1

        # 2. Basal insulin around midnight, as the patient does in the log: it is an input of the model,
        #    not an action of the agent (the agent only decides rapid insulin and sugar)
        if self.basal_U and now % MINUTES_PER_DAY == 0:
            self._step_long = self.basal_U
            self._dirty = True

        # 3. The model's input row, then the forecast (redone only when something new happened)
        row = self._feature_row(now)
        self._hist[:-1] = self._hist[1:]
        self._hist[-1] = scale_rows(row[None], self.scales)[0]
        if self._dirty or self._k >= len(self._plan):
            self._replan()
        correction, u = float(self._plan[self._k]), float(self._unc[self._k])
        self._k += 1

        # 4a. Response to the insulin and the carbohydrates on board, from the equations of env.py
        #     (the models only correct it). The ages are still the ones of this step, as in env.py.
        if self.residual:
            self._phys_cum += self._physiology_5min()
            next_cgm = self._cgm0 + self._phys_cum + correction
        else:
            next_cgm = correction

        # 4. Insulin, carbohydrates and fat get older: their effect is inside the model, but IOB and COB
        #    are still needed for the observation, the shield and the next input row (as in env.py)
        for b in self.active_boluses:
            b["age"] += DT
        self.active_boluses = [b for b in self.active_boluses if b["age"] < 360]
        for c in self.active_carbs:
            c["age"] += DT
        self.active_carbs = [c for c in self.active_carbs if absorbed_fraction(c["age"], c["theta"]) < 0.995]
        for f in self.recent_fat:
            f["age"] += DT
        self.recent_fat = [f for f in self.recent_fat if f["age"] < 720]

        # 5. New glucose: the forecast, inside the range the Libre can read
        prev_cgm = self.cgm
        self.gluco_level = self.cgm = float(np.clip(next_cgm, 40.0, 400.0))
        self.cgm_history = self.cgm_history[1:] + [self.cgm]
        if (prev_cgm >= 80 > self.cgm) or (prev_cgm <= 250 < self.cgm):
            event = True

        # 6. Uncertainty penalty (MOPO) and end of the reliable region
        self._penalty += self.uncertainty_lambda * u * DT / 60
        self._u_last = u
        if u > self.max_uncertainty:
            self._too_uncertain = True

        self.t += DT
        self.minutes_since_bolus += DT
        self.minutes_since_sugar += DT
        return event and self.meal_events

    def step(self, action):
        self._penalty = 0.0
        obs, reward, terminated, truncated, info = super().step(action)
        reward -= self._penalty
        if self._too_uncertain:
            truncated = True          # outside the region the model knows: the episode stops here
        info["uncertainty_mgdl"] = self._u_last
        info["uncertainty_penalty"] = self._penalty
        info["model_horizon_left"] = len(self._plan) - self._k
        return obs, float(reward), terminated, truncated, info


# ------------------------------------------------------------------
# Check and quick evaluation
# ------------------------------------------------------------------

def rollout(env, policy, steps):
    """Runs the environment and returns the 5-minute glucose trace and a few counters."""
    obs, _ = env.reset()
    trace, insulin, sugar, rewards, unc, episodes = [], 0.0, 0.0, [], [], 1
    while len(trace) < steps:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        trace.extend(info["cgm_trace"])
        insulin += info["insulin"]
        sugar += info["sugar"]
        unc.append(info.get("uncertainty_mgdl", 0.0))   # env.py does not have it
        rewards.append(reward)
        if terminated or truncated:
            obs, _ = env.reset()
            episodes += 1
    g = np.array(trace[:steps])
    return {
        "days": len(g) * DT / MINUTES_PER_DAY,
        "mean": g.mean(), "tir": 100 * np.mean((g >= 70) & (g <= 180)),
        "below70": 100 * np.mean(g < 70), "below54": 100 * np.mean(g < 54),
        "above180": 100 * np.mean(g > 180), "above250": 100 * np.mean(g > 250),
        "insulin_day": insulin / (len(g) * DT / MINUTES_PER_DAY),
        "sugar_day": sugar / (len(g) * DT / MINUTES_PER_DAY),
        "reward": float(np.mean(rewards)), "uncertainty": float(np.mean(unc)), "episodes": episodes,
    }


def response_test(env, n=20, dose=5.0):
    """
    How much the environment really reacts to an action. From the same real start, with the same
    meals, it runs 2 hours doing nothing and 2 hours after a single bolus (or 45 g of sugar), and
    measures the difference. This is the test the models of finetune.py fail: without it an
    environment can look perfectly healthy and still teach the agent that insulin does nothing.
    """
    rng = np.random.default_rng(0)
    ends = [int(e) for e in rng.choice(env.window_ends, n, replace=False)]
    shield, steps = env.safety_shield, HORIZON_STEPS
    env.safety_shield = False                      # the shield would cap the test bolus
    out = {}
    for label, action in ((f"bolus {dose:.0f} U", np.array([int(round(dose / env.dose_step)), 0])),
                          ("sugar 45 g", np.array([0, 3]))):
        diffs = []
        for end in ends:
            curves = []
            for act in (np.array([0, 0]), action):
                env.reset(seed=end, options={"window_end": end})
                env.minutes_since_sugar = 240.0     # so that the 15-minute rule does not block the sugar
                trace = []
                first = act
                while len(trace) < steps:
                    _, _, term, trunc, info = env.step(first)
                    trace.extend(info["cgm_trace"])
                    first = np.array([0, 0])
                    if term or trunc:
                        break
                curves.append(np.array(trace[:steps]))
            m = min(len(curves[0]), len(curves[1]))
            if m >= steps:
                diffs.append(curves[1][:steps] - curves[0][:steps])
        d = np.array(diffs).mean(axis=0)
        out[label] = (d[5], d[11], d[23])
    env.safety_shield = shield
    return out


def show(label, r):
    print(f"{label:<28} TIR {r['tir']:5.1f}%  <70 {r['below70']:4.1f}%  <54 {r['below54']:4.1f}%  "
          f">180 {r['above180']:5.1f}%  >250 {r['above250']:4.1f}%  mean {r['mean']:5.1f}  "
          f"insulin {r['insulin_day']:4.1f} U/day  sugar {r['sugar_day']:4.0f} g/day")


def main():
    parser = argparse.ArgumentParser(description="Checks the environment based on the LSTM ensemble.")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--models", default="models/residual", help="folder of the models: models/residual (hybrid) or models/finetune (pure LSTM)")
    parser.add_argument("--agent", help="saved PPO model to evaluate inside the learned model")
    parser.add_argument("--days", type=float, default=10, help="simulated days of the test")
    parser.add_argument("--rollout-hours", type=float, default=12)
    parser.add_argument("--lam", type=float, default=0.02, help="uncertainty penalty per mg/dL")
    args = parser.parse_args()

    env = LSTMGlucoEnv(models_dir=args.models, libre_csv=args.libre_csv, events=args.events,
                       rollout_hours=args.rollout_hours, uncertainty_lambda=args.lam)
    print(f"Models: {len(env.models)} from {args.models} ({env.n_complete} complete days), "
          f"{len(env.window_ends)} possible starting windows")

    from stable_baselines3.common.env_checker import check_env
    check_env(env, warn=True)
    print(f"Environment valid for Gymnasium and stable-baselines3, "
          f"{'hybrid (physiology + correction)' if env.residual else 'pure LSTM'} model, "
          f"ISF {env.ISF:.1f} mg/dL per U, {env.CR_factor:.2f} mg/dL per g")

    print("\n--- Response to the actions (change at 30 / 60 / 120 minutes) ---")
    for label, (d30, d60, d120) in response_test(env).items():
        print(f"  {label:<14} {d30:+7.1f} {d60:+7.1f} {d120:+7.1f} mg/dL")

    steps = int(args.days * MINUTES_PER_DAY / DT)
    print(f"\n--- {args.days:g} simulated days ---")
    show("no insulin, no sugar", rollout(env, lambda o: np.array([0, 0]), steps))
    show("random actions", rollout(env, lambda o: env.action_space.sample(), steps))
    if args.agent:
        from glucogym.env import load_agent
        agent = load_agent(args.agent, env)
        r = rollout(env, lambda o: agent.predict(o, deterministic=True)[0], steps)
        show(f"agent {args.agent}", r)
        print(f"\n  mean reward per decision {r['reward']:.2f}, mean uncertainty {r['uncertainty']:.1f} mg/dL, "
              f"{r['episodes']} episodes")
    print("\nThe safety shield is active: part of the result is its doing, not the agent's.")


if __name__ == "__main__":
    main()
