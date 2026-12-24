import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Physiology simulation step: 5 minutes, like the Libre sensor
DT = 5
MINUTES_PER_DAY = 24 * 60


def insulin_on_board(t, peak=75.0, duration=360.0):
    # Fraction of insulin still to act t minutes after the bolus.
    # Exponential model used by open-source artificial pancreas systems:
    # peak action after `peak` minutes, effect over after `duration` minutes.
    t = np.clip(t, 0.0, duration)
    tau = peak * (1 - peak / duration) / (1 - 2 * peak / duration)
    a = 2 * tau / duration
    s = 1 / (1 - a + (1 + a) * np.exp(-duration / tau))
    return 1 - s * (1 - a) * ((t ** 2 / (tau * duration * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1)


def absorbed_fraction(t, theta):
    # Fraction of carbohydrates already absorbed after t minutes.
    # Gamma curve (shape 2): maximum absorption rate after `theta` minutes, then a long tail.
    x = max(t, 0.0) / theta
    return 1 - (1 + x) * np.exp(-x)


class Gluco_env(gym.Env):

    def __init__(self, randomize_patient=True, episode_days=7, decision_minutes=None,
                 meal_events=True, reward_type="shaped", safety_shield=True,
                 therapy="pen", max_injections_per_day=6, min_dose=None, max_dose=20.0,
                 announce_max_minutes=30, predictive_carbs=False, exercise=False):
        super(Gluco_env, self).__init__()

        # If True, a different virtual patient is sampled at every reset
        self.randomize_patient = randomize_patient
        # Maximum episode length, after which the episode is truncated
        self.episode_minutes = episode_days * MINUTES_PER_DAY
        # Therapy: "pen" (insulin pens, multiple daily injections) or "pump" (automated insulin pump)
        if therapy not in ("pen", "pump"):
            raise ValueError("therapy must be 'pen' or 'pump'")
        self.therapy = therapy
        self.pen_mode = therapy == "pen"
        # Interval between two agent decisions: fixed number of minutes or (min, max).
        # With pens the interval is random, so the agent learns to decide well at any moment;
        # the automated pump decides every 5 minutes, at every sensor reading.
        if decision_minutes is None:
            decision_minutes = (5, 60) if self.pen_mode else 5
        self.decision_minutes = decision_minutes
        # If True the agent also decides when something happens: meal announced or started,
        # glucose dropping below 80 or rising above 250
        self.meal_events = meal_events
        # The patient announces the meal 0 to announce_max_minutes minutes in advance (allows a pre-bolus)
        self.announce_max_minutes = announce_max_minutes
        # Predictive penalty of the reward: if True the predicted glucose also accounts for incoming
        # carbohydrates; if False it only uses insulin on board (original version of the project).
        # Over 3 seeds the original version gave better and more stable results (92.7% ± 0.8 vs 87.9% ± 4.8)
        self.predictive_carbs = predictive_carbs
        # "shaped": original reward of the project; "risk": glycemic risk index;
        # "tight": like "shaped" but centred on the tight range 70-140 (rewards lower peaks more);
        # "safe": like "tight", with the hypo penalty raised to three times the hyper one;
        # "meal": the glucose reward is paid once per meal, on the whole six-hour curve
        self.reward_type = reward_type
        # Safety shield (Safe RL, "shielding"): corrects dangerous actions before applying them.
        # Uses only information the patient knows (sensor, insulin on board, estimated carbs).
        self.safety_shield = safety_shield
        # Pens: few injections per day, half-unit doses, no micro-doses.
        #   Basal (long-acting) insulin is not an agent action: it is assumed to cover the background need.
        # Automated pump: boluses in tenths of a unit with no daily limit, and the agent also
        #   adjusts the basal rate every 5 minutes (from suspended to double), like artificial pancreas systems.
        self.dose_step = 0.5 if self.pen_mode else 0.1   # U per action step
        self.max_dose = max_dose                          # maximum U per bolus
        self.max_injections_per_day = max_injections_per_day  # pens only: rapid-acting injections in 24 hours
        # Beyond the maximum an injection is only allowed in an emergency, as a person would do:
        # high glucose and no recent bolus. Without the exception the agent can be left without insulin for hours;
        # with only a "soft" limit (injections always possible but costly) training gets worse.
        self.emergency_bg = 250.0             # mg/dL
        self.emergency_min_gap = 120.0        # minutes since the last bolus
        self.extra_injection_cost = 10.0
        if min_dose is None:
            min_dose = 1.0 if self.pen_mode else 0.1
        self.min_dose = min_dose         # U: smaller doses are not given
        self.injection_cost = 1.0 if self.pen_mode else 0.1  # cost of each bolus in the reward
        # Weight of the hypo penalty for reward_type "safe", per mg/dL below 70 per hour. At 0.2 it
        # is the old value and a glucose of 250 costs more than one of 50; at 0.6 a hypo weighs three
        # times a hyper of the same distance. Measured on the log, 0.6 cuts the meals whose forecast
        # ends below 70 from 11 to 6 but collapses the policy onto four doses, so the useful value is
        # probably between the two: sweep it with train_mb.py --hypo-weight.
        self.hypo_weight = 0.6

        # --- reward_type "meal": the dose is judged by the meal it covered, not step by step ---
        # Every other reward here is a sum of instantaneous terms: each 5 minutes the agent is paid
        # for where the glucose is right now. That is the wrong shape for the question being asked.
        # A meal dose is ONE action whose consequence spreads over six hours, and the things that
        # make it right or wrong - how high the peak went, whether it came back to target, whether
        # it crashed at the fourth hour - are properties of the whole curve, not of any single point.
        # Four reward variants were tried by moving weights around (hypo penalty 0.2 and 0.6, sugar
        # free and sugar at 3.0) and none of them beat the clinical formula on the single dose,
        # while the staged plan beat it under every one of them. That is the signature of a horizon
        # problem, not of a calibration problem.
        #
        # So with "meal" the per-step glucose reward is suspended while a meal is being digested and
        # paid once, when the window closes, on the shape of the curve the dose produced. Injection
        # and sugar costs stay immediate, because those are consequences of the action itself.
        self.meal_window_min = 360.0     # how long a meal is followed before its dose is judged
        self.meal_window = None          # the window being accumulated, when there is one
        self._pending_reward = 0.0       # score of a window closed deep inside the simulation

        self.basal_levels = [0.0, 0.5, 1.0, 1.5, 2.0]     # pump only: basal relative to normal
        # Sugar: at most one portion every 15 minutes (15-15 rule) and with a cost in the reward.
        # Without the cost the pump agent learns to give a lot of insulin and compensate it with sugar.
        self.sugar_min_gap = 15.0        # minutes between two sugar portions
        # Cost of a 15 g rescue in the reward. It used to be 0.0 in pen mode, "only needed for the
        # pump", and that was the largest hole in this reward: with sugar free, an agent can dose
        # insulin far too high and then buy its way out of every hypoglycaemia it creates, which
        # scores perfectly and is the worst possible strategy for a real person. Trained that way an
        # agent reached TIR 100% in the simulator while eating 24 g of sugar a day. A rescue is not
        # free for the patient and must not be free here: the cost applies to the pen as well.
        self.sugar_cost = 0.5
        self.shield_min_bg = 90.0        # mg/dL: no insulin below this glucose
        self.shield_falling_bg = 120.0   # mg/dL: no insulin below this glucose if it is falling fast
        self.shield_margin = 1.0         # U: margin above the insulin needed for carbs and correction
        self.shield_rescue_bg = 80.0     # mg/dL: below this glucose the shield considers giving sugar
        self.shield_rescue_target = 110.0  # mg/dL: predicted glucose to reach with the sugar
        self.shield_penalty = 0.5        # penalty when the shield has to intervene

        # --- ACTIONS ---
        # 0: Insulin bolus. Pens: 1 step = 0.5 U; pump: 1 step = 0.1 U. Max max_dose U.
        # 1: Fast-acting sugar (0-3). 1 step = 15 g.
        # 2: Pump only: temporary basal (0%, 50%, 100%, 150%, 200% of normal)
        dose_levels = int(round(max_dose / self.dose_step)) + 1
        if self.pen_mode:
            self.action_space = spaces.MultiDiscrete([dose_levels, 4])
        else:
            self.action_space = spaces.MultiDiscrete([dose_levels, 4, len(self.basal_levels)])

        # --- OBSERVATIONS (everything the patient really knows) ---
        # 0: Sensor glucose (normalized)
        # 1: Sensor trend over the last 15 minutes
        # 2: IOB - insulin on board
        # 3: COB - carbohydrates still to be absorbed (estimated by the patient)
        # 4: Fat and protein still to be absorbed (estimate, in carbohydrate-equivalent grams)
        # 5: Carbohydrates of the next announced meal (estimate)
        # 6: Minutes left until the next announced meal
        # 7-8: Time of day (sine and cosine)
        # 9: Minutes since the last bolus
        # 10: Maximum minutes until the next decision
        # 11: Patient ISF (normalized)
        # 12: Patient CR (normalized)
        # 13: Pens: injections still available in the last 24 hours (fraction of the maximum)
        #     Pump: current temporary basal (1 = double the normal rate)
        # With exercise=True, two more, because a person knows they are about to train and knows
        # they trained this afternoon:
        # 14: Training: 0 normally, rising towards 1 as an announced session approaches, 1 during it
        # 15: Sensitivity still raised by the training that is over (0 = none, 1 = the full effect)
        self.exercise = exercise
        self.sessions = []            # filled at reset when exercise is on
        n_obs = 16 if exercise else 14
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(n_obs,), dtype=np.float32)

        # --- VIRTUAL PATIENT PARAMETERS ---
        # ISF: 1 U lowers glucose by 40 mg/dL
        self.ISF = 40.0
        # CR: 1 g of carbohydrates raises glucose by 2.3 mg/dL
        self.CR_factor = 2.3
        # Minutes to peak action of rapid-acting insulin (not observed by the agent), and how long
        # it goes on acting. Both are patient parameters: insulin_curve.py fits them on real data.
        self.insulin_peak = 75.0
        self.insulin_duration = 360.0
        # Ranges of the virtual patients sampled at every reset. They have to contain the real
        # patient the agent will be asked about: fitted on 18 days of Libre data, he has ISF 20.5
        # and CR_factor 1.0, that is below the bottom of the ranges used until now (25 and 1.6).
        # An agent that has never seen a patient this resistant can only extrapolate on him.
        self.ISF_range = (15.0, 60.0)
        # Up to 4.5 and not 3.2: the per-meal fit on the real log puts breakfast at 3.77
        # mg/dL per gram (8.0 g/U with an ISF of 30.2). With the old ceiling that patient was
        # outside anything the agent had ever seen, and the agent answered a 50 g breakfast
        # with 24.5 U and 117 g of rescue sugar.
        self.CR_range = (0.8, 4.5)
        self.insulin_peak_range = (60.0, 90.0)

        # --- PARAMETERS TO CALIBRATE WITH REAL DATA (load_libre.py and compare_sim.py) ---
        # Values chosen by comparing the simulator with 477 days of real Libre data
        self.drift_day_sd = 1.5         # mg/dL/h: mean drift that changes every day (imperfect basal)
        self.drift_noise_sd = 1.5       # mg/dL/h: random change of the drift every 5 minutes
        self.drift_reversion = 0.10     # speed at which the drift returns towards the daily mean
        self.dawn_mean = 2.4            # mg/dL/h between 3 and 7 am: dawn phenomenon (estimated from Libre data)
        self.dawn_sd = 4.0              # day-to-day variability of the dawn phenomenon
        self.sensor_noise_sd = 3.0      # mg/dL: sensor noise
        self.sensor_noise_corr = 0.7    # sensor noise is correlated in time
        self.daily_isf_sd = 0.10        # daily change in sensitivity (sleep, stress, activity:
                                        # to be replaced with Garmin data)
        # Effect of macronutrients on meals (reasonable estimates, to be calibrated with the meal log and the Libre)
        self.stretch_per_fat = 0.012    # each gram of fat stretches complex-carb absorption times by 1.2%
        self.stretch_per_fiber = 0.025  # each gram of fibre stretches them by 2.5%
        self.stretch_max = 2.5          # maximum slowdown
        self.fpu_carb_equiv = 5.0       # carbohydrate-equivalent g per FPU (delayed effect of fat and protein)
        self.fat_resistance = 0.004     # reduction of insulin sensitivity per gram of recent fat
        self.fat_resistance_max = 0.25  # maximum sensitivity reduction
        self.fat_resistance_minutes = 240.0  # characteristic duration of the fat effect on sensitivity
        self.carb_count_error = 0.20    # relative error of the patient's carb counting
        self.fpu_count_error = 0.30     # relative error of the patient's fat and protein estimate

        # --- EXERCISE ---
        # How often, when and for how long: measured on 96 sessions of this patient's watch over
        # 164 days (load_garmin.py). 4.1 sessions a week, 58% of them resistance work, median start
        # 17:40, strength sessions around 77 minutes and cardio around 38.
        self.exercise_per_week = 4.1
        self.exercise_resistance_share = 0.58
        self.exercise_window = (12 * 60, 22 * 60)   # 10th-90th percentile of the real start times
        self.exercise_minutes = {'resistance': (64.0, 96.0), 'aerobic': (23.0, 70.0)}
        self.exercise_announce_minutes = 30         # the patient knows in advance, as for meals
        # What it does to glucose. These are NOT fitted to this patient: a few weeks of log hold too
        # few sessions for that, so they come from the clinical literature on type 1 diabetes.
        #   - aerobic work burns glucose while it lasts: a drop of the order of 1 mg/dL per minute,
        #     the more so the more insulin is on board;
        #   - resistance and interval work often RAISE glucose during the session (adrenaline and
        #     cortisol release glucose from the liver faster than the muscle takes it up);
        #   - both raise insulin sensitivity for hours afterwards, which is what causes the
        #     late hypoglycaemia, typically in the evening or during the night after training.
        self.exercise_uptake = {'aerobic': 1.1, 'resistance': -0.25}   # mg/dL per minute, during it
        self.exercise_uptake_iob = 0.25             # extra uptake per unit of insulin on board
        self.exercise_isf_boost = {'aerobic': 0.30, 'resistance': 0.20}  # sensitivity while it lasts
        self.exercise_after_tau = 300.0             # minutes: half-life of the effect once it is over
        self.exercise_after_max = 480.0             # after this long the session no longer counts

        # Absorption curves (minutes to peak)
        self.theta_sugar = 15.0         # simple sugars of the meal
        self.theta_complex = 35.0       # complex carbohydrates, before fat and fibre
        self.theta_fpu = 150.0          # delayed effect of fat and protein
        self.theta_rescue = 15.0        # fast-acting sugar taken to treat a hypo

        self.rew_arr = []
        self.gluco_arr = []
        self._reset_state()

    # ------------------------------------------------------------------
    # Reset and scenario generation
    # ------------------------------------------------------------------

    def _reset_state(self):
        self.t = 0                      # minutes since the start of the episode
        self.start_minute = 0           # minute of the day at which the episode starts
        self.gluco_level = 120.0
        self.cgm = 120.0
        self.sensor_error = 0.0
        self.cgm_history = [120.0] * 4  # last 15 minutes, one value every 5
        self.drift = 0.0
        self.active_boluses = []        # {'dose', 'age'}
        self.active_carbs = []          # {'grams', 'est_grams', 'theta', 'age', 'kind'}
        self.recent_fat = []            # {'grams', 'age'}
        self.meals = []
        self.next_meal_idx = 0
        self.minutes_since_bolus = 240.0
        self.minutes_since_sugar = 240.0
        self.injection_times = []       # times of the rapid-acting injections
        self.basal_pct = 1.0            # current temporary basal (pump only)
        self.next_interval = 15
        self.days = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        rng = self.np_random

        if self.randomize_patient:
            self.ISF = rng.uniform(*self.ISF_range)
            self.CR_factor = rng.uniform(*self.CR_range)
            self.insulin_peak = rng.uniform(*self.insulin_peak_range)

        self.start_minute = int(rng.integers(0, MINUTES_PER_DAY // DT)) * DT
        self.gluco_level = rng.uniform(100, 160)
        self.cgm = self.gluco_level
        self.cgm_history = [self.cgm] * 4

        # Parameters that change every day (unobserved sleep, stress, activity)
        n_days = self.episode_minutes // MINUTES_PER_DAY + 2
        self.days = [{
            'drift': rng.normal(0, self.drift_day_sd),
            'dawn': rng.normal(self.dawn_mean, self.dawn_sd),
            'isf_mult': float(np.clip(rng.normal(1.0, self.daily_isf_sd), 0.7, 1.3)),
        } for _ in range(n_days)]
        self.drift = self.days[0]['drift']

        self.meals = self._generate_meals(n_days)
        self.sessions = self._generate_exercise(n_days) if self.exercise else []
        self.next_session_idx = 0
        self.next_interval = self._sample_interval()
        return self._get_obs(), {}

    def _generate_meals(self, n_days):
        # Main meals with variable times, amounts and composition, plus a few snacks.
        # Times are in minutes from the start of day 0 of the episode.
        rng = self.np_random
        meals = []
        main = [  # (name, probability, window start, window end, mean carbs)
            ("breakfast", 0.90, 7 * 60, 11 * 60 + 30, 50),
            ("lunch", 0.95, 12 * 60 + 30, 15 * 60 + 30, 85),
            ("dinner", 0.95, 19 * 60, 22 * 60, 80),
        ]
        for day in range(n_days):
            base = day * MINUTES_PER_DAY
            day_meals = []
            for name, prob, start, end, mean_carbs in main:
                if rng.random() < prob:
                    carbs = float(np.clip(rng.lognormal(np.log(mean_carbs), 0.35), 15, 160))
                    day_meals.append(dict(
                        name=name, time=base + int(rng.integers(start // DT, end // DT)) * DT,
                        carbs=carbs, sugars=carbs * rng.uniform(0.08, 0.35),
                        protein=rng.uniform(10, 45), fat=rng.uniform(5, 40), fiber=rng.uniform(2, 12)))
            for _ in range(rng.poisson(0.8)):
                time = base + int(rng.integers(10 * 60 // DT, 23 * 60 // DT)) * DT
                if all(abs(time - m['time']) > 90 for m in day_meals):
                    carbs = rng.uniform(10, 35)
                    day_meals.append(dict(
                        name="snack", time=time, carbs=carbs, sugars=carbs * rng.uniform(0.4, 0.9),
                        protein=rng.uniform(0, 8), fat=rng.uniform(0, 10), fiber=rng.uniform(0, 3)))
            meals.extend(day_meals)

        for m in meals:
            # The patient announces the meal 0 to announce_max_minutes minutes in advance (allows a pre-bolus)
            m['announce'] = m['time'] - int(rng.integers(0, self.announce_max_minutes // DT + 1)) * DT
            # ...and estimates its composition with some error
            m['est_carbs'] = m['carbs'] * float(np.clip(rng.normal(1, self.carb_count_error), 0.5, 1.5))
            m['fpu'] = (4 * m['protein'] + 9 * m['fat']) / 100
            m['est_fpu'] = m['fpu'] * float(np.clip(rng.normal(1, self.fpu_count_error), 0.3, 1.7))
            m['started'] = False

        meals.sort(key=lambda m: m['time'])
        # Keep only the meals after the start of the episode
        return [m for m in meals if m['announce'] >= self.start_minute]

    def _sample_interval(self):
        if isinstance(self.decision_minutes, (tuple, list)):
            lo, hi = self.decision_minutes
            return int(self.np_random.integers(lo // DT, hi // DT + 1)) * DT
        return int(self.decision_minutes)

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def _now(self):
        # Minutes from the start of day 0 of the episode
        return self.start_minute + self.t

    def _hour(self):
        return (self._now() % MINUTES_PER_DAY) / 60.0

    def meal_components(self, carbs, sugars, protein, fat, fiber):
        # Splits a meal into its absorption curves: (name, grams, minutes to peak, kind).
        # Used both by the simulator and by meal_analysis.py, so the rules are written in one place only.
        # Fibre and fat slow down the absorption of complex carbohydrates and lower their peak
        stretch = min(self.stretch_max, 1 + self.stretch_per_fat * fat + self.stretch_per_fiber * fiber)
        # Fat and protein: delayed rise (Warsaw method)
        fpu = (4 * protein + 9 * fat) / 100
        return [
            ("sugars", sugars, self.theta_sugar, 'carbs'),
            ("complex carbs", carbs - sugars, self.theta_complex * stretch, 'carbs'),
            ("fat and protein", fpu * self.fpu_carb_equiv, self.theta_fpu, 'fpu'),
        ]

    def _generate_exercise(self, n_days):
        """
        The training sessions of the episode, in minutes from the start of day 0.

        Same shape as _generate_meals: on each day a session happens with the real frequency, and
        its kind, start and length are drawn from the distribution measured on the watch.
        """
        rng = self.np_random
        sessions = []
        for day in range(n_days):
            if rng.random() >= self.exercise_per_week / 7.0:
                continue
            kind = 'resistance' if rng.random() < self.exercise_resistance_share else 'aerobic'
            lo, hi = self.exercise_minutes[kind]
            start, end = self.exercise_window
            sessions.append(dict(
                kind=kind,
                time=day * MINUTES_PER_DAY + int(rng.integers(start // DT, end // DT)) * DT,
                minutes=float(np.clip(rng.normal((lo + hi) / 2, (hi - lo) / 2.6), 10, 180)),
                started=False, done=False))
        for s in sessions:
            # The patient knows it is coming, as for meals: it is what makes a pre-emptive snack
            # or a smaller meal bolus possible
            s['announce'] = s['time'] - int(rng.integers(0, self.exercise_announce_minutes // DT + 1)) * DT
        return sorted(sessions, key=lambda s: s['time'])

    def _exercise_now(self):
        """The session going on right now, or None."""
        now = self._now()
        for s in self.sessions:
            if s['time'] <= now < s['time'] + s['minutes']:
                return s
        return None

    def _exercise_isf_mult(self):
        """
        Sensitivity multiplier from training: full while a session lasts, then fading away.

        The fading part is the one that matters clinically: hours after the session the same bolus
        lowers glucose more than usual, which is where the late hypoglycaemia comes from.
        """
        if not self.exercise:
            return 1.0
        now = self._now()
        mult = 1.0
        for s in self.sessions:
            if s['time'] > now:
                break
            over = now - (s['time'] + s['minutes'])
            boost = self.exercise_isf_boost[s['kind']]
            if over < 0:
                mult += boost                                     # the session is going on
            elif over < self.exercise_after_max:
                mult += boost * float(np.exp(-over / self.exercise_after_tau))
        return mult

    def _exercise_uptake(self):
        """mg/dL taken up by the muscle in this 5-minute step, 0 outside a session."""
        s = self._exercise_now()
        if s is None:
            return 0.0
        per_minute = self.exercise_uptake[s['kind']] + self.exercise_uptake_iob * self._iob()
        return per_minute * DT

    def fat_isf_reduction(self, fat_load):
        # Reduction of insulin sensitivity due to recent fat (0.1 = -10%)
        return min(self.fat_resistance_max, self.fat_resistance * fat_load)

    def _start_meal(self, m):
        m['started'] = True
        # A meal can legitimately have no carbohydrates (meat and cheese) or no fat and protein,
        # and the ratio between the estimate and the truth is then meaningless: 1.0, no error.
        carb_ratio = m['est_carbs'] / m['carbs'] if m['carbs'] else 1.0
        fpu_ratio = m['est_fpu'] / m['fpu'] if m['fpu'] else 1.0
        for _, grams, theta, kind in self.meal_components(m['carbs'], m['sugars'], m['protein'], m['fat'], m['fiber']):
            # The patient only knows the grams with the error of their own estimate
            est = grams * (fpu_ratio if kind == 'fpu' else carb_ratio)
            self.active_carbs.append(dict(grams=grams, est_grams=est, theta=theta, age=0.0, kind=kind))
        self.recent_fat.append(dict(grams=m['fat'], age=0.0))

    def _simulate_5min(self):
        # Advances the physiology by 5 minutes. Returns True if an event happened that requires a decision.
        event = False
        now = self._now()
        day = self.days[min(now // MINUTES_PER_DAY, len(self.days) - 1)]

        # Meal announcement and start
        for m in self.meals[self.next_meal_idx:]:
            if m['announce'] > now:
                break
            if m['announce'] == now:
                event = True
            if m['time'] <= now and not m['started']:
                self._start_meal(m)
                # _simulate_5min has no reward of its own, so the window that closes because a new
                # meal begins parks its score here and step() collects it.
                self._pending_reward += self._open_meal_window()
                event = True
        while self.next_meal_idx < len(self.meals) and self.meals[self.next_meal_idx]['started']:
            self.next_meal_idx += 1

        # Insulin sensitivity: changes every day, drops after fatty meals, rises with training
        fat_load = sum(f['grams'] * np.exp(-f['age'] / self.fat_resistance_minutes) for f in self.recent_fat)
        isf_eff = self.ISF * day['isf_mult'] * (1 - self.fat_isf_reduction(fat_load)) * self._exercise_isf_mult()

        # Pump: a basal different from normal is equivalent to extra (or less) insulin every 5 minutes
        if not self.pen_mode and self.basal_pct != 1.0:
            self.active_boluses.append({'dose': (self.basal_pct - 1.0) * self._basal_rate() * DT / 60, 'age': 0.0})

        # Insulin effect
        drop = 0.0
        if self.active_boluses:
            # Vectorized over all boluses at once (with the pump there can be dozens)
            doses = np.array([b['dose'] for b in self.active_boluses])
            ages = np.array([b['age'] for b in self.active_boluses])
            frac = (insulin_on_board(ages, self.insulin_peak, self.insulin_duration)
                    - insulin_on_board(ages + DT, self.insulin_peak, self.insulin_duration))
            drop = float(np.dot(doses, frac)) * isf_eff
            for b in self.active_boluses:
                b['age'] += DT
        self.active_boluses = [b for b in self.active_boluses if b['age'] < 360]

        # Carbohydrate effect (meals, fast-acting sugar, fat and protein)
        rise = 0.0
        for c in self.active_carbs:
            frac = absorbed_fraction(c['age'] + DT, c['theta']) - absorbed_fraction(c['age'], c['theta'])
            rise += c['grams'] * self.CR_factor * frac
            c['age'] += DT
        self.active_carbs = [c for c in self.active_carbs if absorbed_fraction(c['age'], c['theta']) < 0.995]
        for f in self.recent_fat:
            f['age'] += DT
        self.recent_fat = [f for f in self.recent_fat if f['age'] < 720]

        # Drift (imperfect basal, liver): changes slowly, with memory, plus the dawn phenomenon
        target = day['drift'] + (day['dawn'] if 3 <= self._hour() < 7 else 0.0)
        self.drift += self.drift_reversion * (target - self.drift) + self.np_random.normal(0, self.drift_noise_sd)

        # Glucose burnt by the muscle while a session lasts (0 outside one, negative for the
        # resistance work that raises glucose instead)
        uptake = self._exercise_uptake()

        self.gluco_level = float(np.clip(
            self.gluco_level + rise - drop - uptake + self.drift * DT / 60, 0, 600))

        # Sensor: true glucose plus time-correlated noise, values between 40 and 400 like the Libre
        self.sensor_error = (self.sensor_noise_corr * self.sensor_error
                             + self.np_random.normal(0, self.sensor_noise_sd))
        prev_cgm = self.cgm
        self.cgm = float(np.clip(self.gluco_level + self.sensor_error, 40, 400))
        self.cgm_history = self.cgm_history[1:] + [self.cgm]

        if (prev_cgm >= 80 > self.cgm) or (prev_cgm <= 250 < self.cgm):
            event = True

        self.t += DT
        self.minutes_since_bolus += DT
        self.minutes_since_sugar += DT
        return event and self.meal_events

    def step(self, action):
        take_insulin_idx, take_sugar_idx = action[0], action[1]

        # 1. Decoding (real values)
        insulin_dose = take_insulin_idx * self.dose_step
        sugar_dose = take_sugar_idx * 15.0
        basal_pct = 1.0 if self.pen_mode else self.basal_levels[action[2]]

        # 2. Safety shield
        requested_insulin = insulin_dose
        shield_active = False
        if self.safety_shield:
            requested = (insulin_dose, sugar_dose, basal_pct)
            insulin_dose, sugar_dose, basal_pct = self._shield(insulin_dose, sugar_dose, basal_pct)
            shield_active = (insulin_dose, sugar_dose, basal_pct) != requested
        self.basal_pct = 1.0 if self.pen_mode else basal_pct

        # Sugar at most every 15 minutes (the shield already follows this rule)
        if sugar_dose > 0 and self.minutes_since_sugar < self.sugar_min_gap:
            sugar_dose = 0.0

        # 3. Minimum dose, and for pens a daily maximum (with an exception for emergencies)
        extra_injection = False
        if insulin_dose > 0 and insulin_dose < self.min_dose - 1e-9:
            insulin_dose = 0.0
        if self.pen_mode and insulin_dose > 0:
            if self._injections_left() == 0:
                if self.cgm >= self.emergency_bg and self.minutes_since_bolus >= self.emergency_min_gap:
                    extra_injection = True
                else:
                    insulin_dose = 0.0

        # 4. Apply the actions
        if insulin_dose > 0:
            self.active_boluses.append({'dose': insulin_dose, 'age': 0.0})
            self.minutes_since_bolus = 0.0
            self.injection_times.append(self.t)
        if sugar_dose > 0:
            self.active_carbs.append(dict(grams=sugar_dose, est_grams=sugar_dose,
                                          theta=self.theta_rescue, age=0.0, kind='carbs'))
            self.minutes_since_sugar = 0.0

        # 5. Simulate until the next decision (or the first event)
        reward = -self.injection_cost if insulin_dose > 0 else 0.0
        reward -= self.sugar_cost * sugar_dose / 15.0
        if extra_injection:
            reward -= self.extra_injection_cost
        if shield_active:
            reward -= self.shield_penalty  # the agent learns not to need the shield
        terminated = False
        reward += self._pending_reward
        self._pending_reward = 0.0
        glucose_trace, cgm_trace, minute_trace = [], [], []
        elapsed = 0
        while True:
            event = self._simulate_5min()
            elapsed += DT
            glucose_trace.append(self.gluco_level)
            cgm_trace.append(self.cgm)
            minute_trace.append(self.t)
            self.gluco_arr.append(self.gluco_level)

            # Clinical death
            if self.gluco_level < 20 or self.gluco_level >= 590:
                terminated = True
                reward = -100.0
                break
            # Inside a meal window the glucose is recorded, not paid for: the whole curve is
            # settled in one go when the window closes, which is the only place the shape of the
            # excursion can be seen. The test is made BEFORE the window may close in this very
            # iteration, so these five minutes are never paid twice.
            digesting = self.meal_window is not None
            if digesting:
                w = self.meal_window
                w["minutes"] += DT
                w["samples"].append(float(self.gluco_level))
                w["peak"] = max(w["peak"], float(self.gluco_level))
                if w["minutes"] >= self.meal_window_min:
                    reward += self._close_meal_window()
            else:
                reward += self._calculate_reward(self.gluco_level, self._trend_per_hour(),
                                                 self._iob()) * DT / 60
            reward += self._pending_reward
            self._pending_reward = 0.0
            if elapsed >= self.next_interval or event or self.t >= self.episode_minutes:
                break

        truncated = self.t >= self.episode_minutes and not terminated
        self.next_interval = self._sample_interval()
        self.rew_arr.append(reward)

        info = {
            'glucose': self.gluco_level,
            'cgm': self.cgm,
            'insulin': insulin_dose,
            'insulin_requested': requested_insulin,
            'shield_active': shield_active,
            'basal_pct': self.basal_pct,
            'injections_24h': sum(1 for t in self.injection_times if self.t - t < MINUTES_PER_DAY),
            'extra_injection': extra_injection,
            'sugar': sugar_dose,
            'iob': self._iob(),
            'cob': self._cob(),
            'hour': self._hour(),
            'dt': elapsed,
            't': self.t,
            'glucose_trace': glucose_trace,
            'cgm_trace': cgm_trace,
            'minute_trace': minute_trace,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _shield(self, insulin_dose, sugar_dose, basal_pct=1.0):
        cgm, trend, iob = self.cgm, self._trend_per_hour(), self._iob()

        # 1. No insulin if glucose is low, or if it is falling fast.
        #    With the pump the basal cannot be increased, and below 80 it is suspended.
        if cgm < self.shield_min_bg or (cgm < self.shield_falling_bg and trend < -30):
            insulin_dose = 0.0
            basal_pct = 0.0 if cgm < self.shield_rescue_bg else min(basal_pct, 1.0)
        elif basal_pct > 1.0 and cgm < 120:
            basal_pct = 1.0

        # 2. Insulin on board cannot exceed what is needed for the expected carbohydrates
        #    (ongoing, announced, fat and protein) plus the correction, plus a margin
        if insulin_dose > 0:
            now = self._now()
            pending = sum(m['est_carbs'] + m['est_fpu'] * self.fpu_carb_equiv
                          for m in self.meals[self.next_meal_idx:] if m['announce'] <= now and not m['started'])
            carbs = self._cob('carbs', estimated=True) + self._cob('fpu', estimated=True) + pending
            needed = carbs * self.CR_factor / self.ISF + max(0.0, cgm - 110.0) / self.ISF
            max_dose = max(0.0, needed + self.shield_margin - iob)
            insulin_dose = min(insulin_dose, np.floor(max_dose / self.dose_step + 1e-9) * self.dose_step)

        # 3. Automatic sugar (at most every 15 minutes, as in the 15-15 rule):
        #    if glucose is low or falling fast, estimate where it will end up given insulin on board
        #    and incoming carbs, and give 15 to 45 g in proportion to the deficit
        if self.minutes_since_sugar >= 15 and (cgm < self.shield_rescue_bg or (cgm < 110 and trend < -60)):
            carbs_coming = self._cob('carbs', estimated=True) + self._cob('fpu', estimated=True)
            predicted = cgm + carbs_coming * self.CR_factor - (iob + insulin_dose) * self.ISF
            if cgm < 65 or predicted < 70:
                deficit = self.shield_rescue_target - min(predicted, cgm)
                portions = int(np.clip(np.ceil(deficit / (15 * self.CR_factor)), 1, 3))
                sugar_dose = max(sugar_dose, 15.0 * portions)
                basal_pct = 0.0

        return insulin_dose, sugar_dose, basal_pct

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _open_meal_window(self):
        """Start following a meal, closing the previous window first if one is still open."""
        if self.reward_type != "meal":
            return 0.0
        carried = self._close_meal_window()
        self.meal_window = {"start_bg": float(self.gluco_level), "minutes": 0.0, "samples": [],
                            "peak": float(self.gluco_level)}
        return carried

    def _close_meal_window(self):
        """Score the window that just ended, on the curve as a whole. Returns the reward."""
        w, self.meal_window = self.meal_window, None
        if not w or not w["samples"]:
            return 0.0
        v = np.array(w["samples"], dtype=np.float64)
        hours = max(w["minutes"] / 60.0, 1e-6)
        tir = float(np.mean((v >= 70) & (v <= 180)))
        low = float(np.mean(v < 70))
        # Scaled to the per-step reward it replaces: a perfect six hours is worth 2.0 an hour, the
        # same as sitting at target, so switching reward type does not rescale the whole problem.
        r = hours * (2.0 * tir - 6.0 * low)
        r -= max(0.0, w["peak"] - 180.0) * 0.02      # the peak is charged once, not once per step
        r -= abs(float(v[-1]) - 110.0) / 20.0        # and where the dose left the patient
        return float(r)

    def _calculate_reward(self, bg, trend, iob):
        # Reward per hour: it is multiplied by the step length (5 minutes = 1/12)
        if self.reward_type == "risk":
            # Glycemic risk index (Kovatchev): 0 at 112.5 mg/dL, grows equally in hypo and hyper
            f = 1.509 * (np.log(max(bg, 1.0)) ** 1.084 - 5.381)
            return 2.0 - 10 * f ** 2 / 5

        # Clinical goal: Time in Range (70-180), optimum 110.
        # With "tight" the goal is the tight range 70-140: narrower bell and penalty already above 140
        tight = self.reward_type in ("tight", "safe")
        width, hyper_from = (30.0, 140.0) if tight else (50.0, 180.0)

        # 1. Distance from target (Gaussian)
        error = abs(bg - 110)
        r = np.exp(- (error / width)**2) * 2.0 # Max +2

        # 2. Hypo/hyper penalty
        #
        # The weights below are not interchangeable, and the first version of this reward had them
        # the wrong way round. With hypo at 0.2 and hyper at 0.05, a glucose of 50 mg/dL costs
        # (70-50)*0.2 = 4.0 per hour while a glucose of 250 costs (250-140)*0.05 = 5.5: the agent was
        # punished MORE for an afternoon at 250 than for a hypoglycaemia at 50, and only below 40 did
        # the two level out. That is backwards, it is the opposite of the 3-to-1 that ideal_dose uses
        # to judge the result, and it is enough on its own to explain an agent that doses high: in
        # the simulator, overshooting was the cheaper mistake.
        #
        # "safe" keeps the tight range of "tight" and fixes the asymmetry: a hypoglycaemia of a given
        # depth below 70 weighs three times what the same distance above the hyper threshold weighs,
        # which is the usual clinical trade-off. The old weights are left on "shaped" and "tight" so
        # that the agents already trained with them stay reproducible.
        hypo_w = self.hypo_weight if self.reward_type == "safe" else 0.2
        if bg < 70:
            r -= (70 - bg) * hypo_w
        if bg > hyper_from:
            r -= (bg - hyper_from) * 0.05 # Hyper penalized linearly

        # 3. "Safety" penalty on IOB
        # If glucose is falling or low and there is still a lot of insulin on board,
        # a hypo is coming soon. It MUST be penalized NOW.
        # Rough estimate of glucose in about one hour (with predictive_carbs it also counts incoming carbs,
        # ongoing and already announced, so that a pre-bolus is not mistaken for an upcoming hypo)
        predicted_bg = bg + trend - (iob * self.ISF * 0.5)
        if self.predictive_carbs:
            predicted_bg += self._carbs_expected() * self.CR_factor * 0.5
        if predicted_bg < 50:
            r -= 2.0 # Predictive penalty

        return r

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _iob(self):
        if not self.active_boluses:
            return 0
        doses = np.array([b['dose'] for b in self.active_boluses])
        ages = np.array([b['age'] for b in self.active_boluses])
        return float(np.dot(doses, insulin_on_board(ages, self.insulin_peak, self.insulin_duration)))

    def _cob(self, kind='carbs', estimated=False):
        key = 'est_grams' if estimated else 'grams'
        return sum(c[key] * (1 - absorbed_fraction(c['age'], c['theta']))
                   for c in self.active_carbs if c['kind'] == kind)

    def _carbs_expected(self):
        # Carbohydrates the patient knows are coming (estimated): ongoing, fat and protein, announced meal
        now = self._now()
        pending = sum(m['est_carbs'] + m['est_fpu'] * self.fpu_carb_equiv
                      for m in self.meals[self.next_meal_idx:] if m['announce'] <= now and not m['started'])
        return self._cob('carbs', estimated=True) + self._cob('fpu', estimated=True) + pending

    def _basal_rate(self):
        # Patient's normal basal rate in U/h, estimated with the 1800 rule (total daily dose = 1800 / ISF)
        # with basal equal to 45% of the total
        return 0.45 * (1800.0 / self.ISF) / 24

    def _injections_left(self):
        recent = sum(1 for t in self.injection_times if self.t - t < MINUTES_PER_DAY)
        return max(0, self.max_injections_per_day - recent)

    def _trend_per_hour(self):
        # Sensor change over the last 15 minutes, scaled to mg/dL per hour
        return (self.cgm_history[-1] - self.cgm_history[0]) * 4

    def _get_obs(self):
        now = self._now()
        pending = [m for m in self.meals[self.next_meal_idx:]
                   if m['announce'] <= now and not m['started']]
        pending_carbs = pending[0]['est_carbs'] if pending else 0.0
        time_to_meal = (pending[0]['time'] - now) if pending else 0.0
        angle = 2 * np.pi * self._hour() / 24

        obs = np.array([
            (self.cgm - 110.0) / 200.0,
            self._trend_per_hour() / 50.0,
            self._iob() / 10.0,                              # Normalized by 10 U
            self._cob('carbs', estimated=True) / 100.0,      # Normalized by 100 g
            self._cob('fpu', estimated=True) / 50.0,
            pending_carbs / 100.0,
            time_to_meal / 30.0,
            np.sin(angle),
            np.cos(angle),
            min(self.minutes_since_bolus, 240.0) / 240.0,
            self.next_interval / 60.0,
            (self.ISF - 40.0) / 20.0,
            (self.CR_factor - 2.3) / 1.0,
            self._injections_left() / self.max_injections_per_day if self.pen_mode else self.basal_pct / 2,
        ], dtype=np.float32)
        if self.exercise:
            session = self._exercise_now()
            if session is not None:
                coming = 1.0
            else:
                ahead = [s for s in self.sessions if s['announce'] <= now < s['time']]
                coming = 1.0 - (ahead[0]['time'] - now) / max(self.exercise_announce_minutes, 1) if ahead else 0.0
            # The leftover sensitivity of a session that is over, as a fraction of the full effect
            after = (self._exercise_isf_mult() - 1.0) / max(self.exercise_isf_boost.values())
            obs = np.append(obs, np.array([coming, 0.0 if session is not None else after],
                                          dtype=np.float32))
        # Clipping to always stay inside the observation_space
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def observe(self):
        # Current observation: used to ask the agent for a decision at any moment
        return self._get_obs()

    def render(self):
        pass

    def get_res(self):
        return self.rew_arr, self.gluco_arr


def load_agent(path, env=None):
    # Loads a saved PPO model, even with a numpy version different from the one used for training.
    # Besides the network weights, the file contains some pickled objects (spaces, training buffers)
    # that depend on the numpy version: here they are rebuilt from the environment.
    from stable_baselines3 import PPO
    env = env or Gluco_env()
    custom = {
        "observation_space": env.observation_space,
        "action_space": env.action_space,
        "lr_schedule": lambda _: 0.0,
        "learning_rate": 0.0,
        "clip_range": lambda _: 0.0,
        "_last_obs": None,
        "_last_episode_starts": None,
        "ep_info_buffer": None,
        "ep_success_buffer": None,
    }
    return PPO.load(path, custom_objects=custom)
