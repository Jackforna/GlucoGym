import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Passo della simulazione fisiologica: 5 minuti, come il sensore Libre
DT = 5
MINUTES_PER_DAY = 24 * 60


def insulin_on_board(t, peak=75.0, duration=360.0):
    # Frazione di insulina ancora da agire dopo t minuti dal bolo.
    # Modello esponenziale usato dai sistemi open source di pancreas artificiale:
    # picco di azione dopo `peak` minuti, effetto finito dopo `duration` minuti.
    t = np.clip(t, 0.0, duration)
    tau = peak * (1 - peak / duration) / (1 - 2 * peak / duration)
    a = 2 * tau / duration
    s = 1 / (1 - a + (1 + a) * np.exp(-duration / tau))
    return 1 - s * (1 - a) * ((t ** 2 / (tau * duration * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1)


def absorbed_fraction(t, theta):
    # Frazione di carboidrati già assorbita dopo t minuti.
    # Curva gamma (forma 2): velocità di assorbimento massima dopo `theta` minuti, poi coda lunga.
    x = max(t, 0.0) / theta
    return 1 - (1 + x) * np.exp(-x)


class Gluco_env(gym.Env):

    def __init__(self, randomize_patient=True, episode_days=7, decision_minutes=None,
                 meal_events=True, reward_type="shaped", safety_shield=True,
                 therapy="pen", max_injections_per_day=6, min_dose=None, max_dose=20.0,
                 announce_max_minutes=30, predictive_carbs=False):
        super(Gluco_env, self).__init__()

        # Se True, ad ogni reset viene estratto un paziente virtuale diverso
        self.randomize_patient = randomize_patient
        # Durata massima di un episodio, oltre la quale l'episodio viene troncato
        self.episode_minutes = episode_days * MINUTES_PER_DAY
        # Terapia: "pen" (penne, multiniettiva) oppure "pump" (microinfusore automatico)
        if therapy not in ("pen", "pump"):
            raise ValueError("therapy deve essere 'pen' oppure 'pump'")
        self.therapy = therapy
        self.pen_mode = therapy == "pen"
        # Intervallo tra due decisioni dell'agente: numero fisso di minuti oppure (minimo, massimo).
        # Con le penne l'intervallo è casuale, così l'agente impara a decidere bene in qualsiasi momento;
        # il microinfusore automatico decide ogni 5 minuti, a ogni lettura del sensore.
        if decision_minutes is None:
            decision_minutes = (5, 60) if self.pen_mode else 5
        self.decision_minutes = decision_minutes
        # Se True l'agente decide anche quando succede qualcosa: pasto annunciato o iniziato,
        # glicemia che scende sotto 80 o sale sopra 250
        self.meal_events = meal_events
        # Il paziente annuncia il pasto da 0 a announce_max_minutes minuti prima (possibilità di prebolo)
        self.announce_max_minutes = announce_max_minutes
        # Penalità predittiva della reward: se True la glicemia prevista tiene conto anche dei carboidrati
        # in arrivo; se False usa solo l'insulina attiva (versione originale del progetto).
        # Su 3 seed la versione originale ha dato risultati migliori e più stabili (92.7% ± 0.8 contro 87.9% ± 4.8)
        self.predictive_carbs = predictive_carbs
        # "shaped": reward originale del progetto; "risk": indice di rischio glicemico;
        # "tight": come "shaped" ma centrata sul range stretto 70-140 (premia di più l'abbassamento dei picchi)
        self.reward_type = reward_type
        # Scudo di sicurezza (Safe RL, "shielding"): corregge le azioni pericolose prima di applicarle.
        # Usa solo informazioni che il paziente conosce (sensore, insulina attiva, carboidrati stimati).
        self.safety_shield = safety_shield
        # Penne: poche iniezioni al giorno, dosi a mezze unità, niente microdosi.
        #   La basale (lenta) non è un'azione dell'agente: si assume che copra il fabbisogno di fondo.
        # Microinfusore automatico: boli a decimi di unità senza limite giornaliero, e in più l'agente
        #   regola la basale ogni 5 minuti (da sospesa al doppio), come i sistemi di pancreas artificiale.
        self.dose_step = 0.5 if self.pen_mode else 0.1   # U per gradino dell'azione
        self.max_dose = max_dose                          # U massime per bolo
        self.max_injections_per_day = max_injections_per_day  # solo penne: iniezioni di rapida in 24 ore
        # Oltre il massimo si può iniettare solo in emergenza, come farebbe una persona:
        # glicemia alta e nessun bolo recente. Senza eccezione l'agente può restare senza insulina per ore,
        # con un limite solo "morbido" (iniezioni sempre possibili ma costose) l'addestramento peggiora.
        self.emergency_bg = 250.0             # mg/dL
        self.emergency_min_gap = 120.0        # minuti dall'ultimo bolo
        self.extra_injection_cost = 10.0
        if min_dose is None:
            min_dose = 1.0 if self.pen_mode else 0.1
        self.min_dose = min_dose         # U: dosi più piccole non vengono fatte
        self.injection_cost = 1.0 if self.pen_mode else 0.1  # costo di ogni bolo nella reward
        self.basal_levels = [0.0, 0.5, 1.0, 1.5, 2.0]     # solo microinfusore: basale rispetto al normale
        # Zucchero: al massimo una porzione ogni 15 minuti (regola del 15-15) e con un costo nella reward.
        # Senza costo l'agente del microinfusore impara a fare tantissima insulina compensandola con zucchero.
        self.sugar_min_gap = 15.0        # minuti tra due porzioni di zucchero
        self.sugar_cost = 0.0 if self.pen_mode else 0.5  # costo per porzione da 15 g (serve solo al microinfusore)
        self.shield_min_bg = 90.0        # mg/dL: sotto questa glicemia niente insulina
        self.shield_falling_bg = 120.0   # mg/dL: sotto questa glicemia, se scende in fretta, niente insulina
        self.shield_margin = 1.0         # U: margine oltre l'insulina necessaria per carboidrati e correzione
        self.shield_rescue_bg = 80.0     # mg/dL: sotto questa glicemia lo scudo valuta se dare zucchero
        self.shield_rescue_target = 110.0  # mg/dL: glicemia prevista da raggiungere con lo zucchero
        self.shield_penalty = 0.5        # penalità quando lo scudo deve intervenire

        # --- AZIONI ---
        # 0: Bolo di insulina. Penne: 1 step = 0.5 U; microinfusore: 1 step = 0.1 U. Max max_dose U.
        # 1: Zucchero rapido (0-3). 1 step = 15 g.
        # 2: Solo microinfusore: basale temporanea (0%, 50%, 100%, 150%, 200% del normale)
        dose_levels = int(round(max_dose / self.dose_step)) + 1
        if self.pen_mode:
            self.action_space = spaces.MultiDiscrete([dose_levels, 4])
        else:
            self.action_space = spaces.MultiDiscrete([dose_levels, 4, len(self.basal_levels)])

        # --- OSSERVAZIONI (tutto ciò che il paziente sa davvero) ---
        # 0: Glicemia del sensore (normalizzata)
        # 1: Trend del sensore negli ultimi 15 minuti
        # 2: IOB - insulina ancora attiva
        # 3: COB - carboidrati ancora da assorbire (stimati dal paziente)
        # 4: Grassi e proteine ancora da assorbire (stima, in grammi equivalenti di carboidrati)
        # 5: Carboidrati del prossimo pasto già annunciato (stima)
        # 6: Minuti mancanti al prossimo pasto annunciato
        # 7-8: Ora del giorno (seno e coseno)
        # 9: Minuti dall'ultimo bolo
        # 10: Minuti massimi alla prossima decisione
        # 11: ISF del paziente (normalizzato)
        # 12: CR del paziente (normalizzato)
        # 13: Penne: iniezioni ancora disponibili nelle ultime 24 ore (frazione del massimo)
        #     Microinfusore: basale temporanea attuale (1 = doppio del normale)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(14,), dtype=np.float32)

        # --- PARAMETRI PAZIENTE VIRTUALE ---
        # ISF: 1 U abbassa la glicemia di 40 mg/dL
        self.ISF = 40.0
        # CR: 1 g di carboidrati alza la glicemia di 2.3 mg/dL
        self.CR_factor = 2.3
        # Minuti al picco di azione dell'insulina rapida (non osservato dall'agente)
        self.insulin_peak = 75.0
        # Range dei pazienti virtuali estratti a ogni reset
        self.ISF_range = (25.0, 60.0)
        self.CR_range = (1.6, 3.2)
        self.insulin_peak_range = (60.0, 90.0)

        # --- PARAMETRI DA TARARE CON I DATI REALI (load_libre.py e compare_sim.py) ---
        # Valori scelti confrontando il simulatore con 477 giorni di dati Libre reali
        self.drift_day_sd = 1.5         # mg/dL/h: deriva media diversa ogni giorno (basale non perfetta)
        self.drift_noise_sd = 1.5       # mg/dL/h: variazione casuale della deriva ogni 5 minuti
        self.drift_reversion = 0.10     # velocità con cui la deriva torna verso la media del giorno
        self.dawn_mean = 2.4            # mg/dL/h tra le 3 e le 7: fenomeno alba (stima dai dati Libre)
        self.dawn_sd = 4.0              # variabilità del fenomeno alba da un giorno all'altro
        self.sensor_noise_sd = 3.0      # mg/dL: rumore del sensore
        self.sensor_noise_corr = 0.7    # il rumore del sensore è correlato nel tempo
        self.daily_isf_sd = 0.10        # variazione giornaliera della sensibilità (sonno, stress, attività:
                                        # da sostituire con i dati Garmin)
        # Effetto dei macronutrienti sui pasti (stime ragionevoli, da tarare con il registro pasti e il Libre)
        self.stretch_per_fat = 0.012    # ogni grammo di grassi allunga i tempi dei carboidrati complessi dell'1.2%
        self.stretch_per_fiber = 0.025  # ogni grammo di fibre li allunga del 2.5%
        self.stretch_max = 2.5          # rallentamento massimo
        self.fpu_carb_equiv = 5.0       # g di carboidrati equivalenti per FPU (effetto ritardato di grassi e proteine)
        self.fat_resistance = 0.004     # riduzione della sensibilità all'insulina per grammo di grassi recenti
        self.fat_resistance_max = 0.25  # riduzione massima della sensibilità
        self.fat_resistance_minutes = 240.0  # durata caratteristica dell'effetto dei grassi sulla sensibilità
        self.carb_count_error = 0.20    # errore relativo con cui il paziente stima i carboidrati
        self.fpu_count_error = 0.30     # errore relativo con cui il paziente stima grassi e proteine

        # Curve di assorbimento (minuti al picco)
        self.theta_sugar = 15.0         # zuccheri semplici del pasto
        self.theta_complex = 35.0       # carboidrati complessi, prima di grassi e fibre
        self.theta_fpu = 150.0          # effetto ritardato di grassi e proteine
        self.theta_rescue = 15.0        # zucchero rapido preso per correggere un'ipoglicemia

        self.rew_arr = []
        self.gluco_arr = []
        self._reset_state()

    # ------------------------------------------------------------------
    # Reset e generazione dello scenario
    # ------------------------------------------------------------------

    def _reset_state(self):
        self.t = 0                      # minuti dall'inizio dell'episodio
        self.start_minute = 0           # minuto del giorno a cui inizia l'episodio
        self.gluco_level = 120.0
        self.cgm = 120.0
        self.sensor_error = 0.0
        self.cgm_history = [120.0] * 4  # ultimi 15 minuti, un valore ogni 5
        self.drift = 0.0
        self.active_boluses = []        # {'dose', 'age'}
        self.active_carbs = []          # {'grams', 'est_grams', 'theta', 'age', 'kind'}
        self.recent_fat = []            # {'grams', 'age'}
        self.meals = []
        self.next_meal_idx = 0
        self.minutes_since_bolus = 240.0
        self.minutes_since_sugar = 240.0
        self.injection_times = []       # minuti delle iniezioni di rapida
        self.basal_pct = 1.0            # basale temporanea attuale (solo microinfusore)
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

        # Parametri che cambiano ogni giorno (sonno, stress, attività non osservati)
        n_days = self.episode_minutes // MINUTES_PER_DAY + 2
        self.days = [{
            'drift': rng.normal(0, self.drift_day_sd),
            'dawn': rng.normal(self.dawn_mean, self.dawn_sd),
            'isf_mult': float(np.clip(rng.normal(1.0, self.daily_isf_sd), 0.7, 1.3)),
        } for _ in range(n_days)]
        self.drift = self.days[0]['drift']

        self.meals = self._generate_meals(n_days)
        self.next_interval = self._sample_interval()
        return self._get_obs(), {}

    def _generate_meals(self, n_days):
        # Pasti principali con orari, quantità e composizione variabili, più qualche spuntino.
        # I tempi sono in minuti dall'inizio del giorno 0 dell'episodio.
        rng = self.np_random
        meals = []
        main = [  # (nome, probabilità, inizio finestra, fine finestra, carboidrati medi)
            ("colazione", 0.90, 7 * 60, 11 * 60 + 30, 50),
            ("pranzo", 0.95, 12 * 60 + 30, 15 * 60 + 30, 85),
            ("cena", 0.95, 19 * 60, 22 * 60, 80),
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
                        name="spuntino", time=time, carbs=carbs, sugars=carbs * rng.uniform(0.4, 0.9),
                        protein=rng.uniform(0, 8), fat=rng.uniform(0, 10), fiber=rng.uniform(0, 3)))
            meals.extend(day_meals)

        for m in meals:
            # Il paziente annuncia il pasto da 0 a announce_max_minutes minuti prima (possibilità di prebolo)
            m['announce'] = m['time'] - int(rng.integers(0, self.announce_max_minutes // DT + 1)) * DT
            # ...e ne stima la composizione con un certo errore
            m['est_carbs'] = m['carbs'] * float(np.clip(rng.normal(1, self.carb_count_error), 0.5, 1.5))
            m['fpu'] = (4 * m['protein'] + 9 * m['fat']) / 100
            m['est_fpu'] = m['fpu'] * float(np.clip(rng.normal(1, self.fpu_count_error), 0.3, 1.7))
            m['started'] = False

        meals.sort(key=lambda m: m['time'])
        # Si tengono solo i pasti dopo l'inizio dell'episodio
        return [m for m in meals if m['announce'] >= self.start_minute]

    def _sample_interval(self):
        if isinstance(self.decision_minutes, (tuple, list)):
            lo, hi = self.decision_minutes
            return int(self.np_random.integers(lo // DT, hi // DT + 1)) * DT
        return int(self.decision_minutes)

    # ------------------------------------------------------------------
    # Dinamica
    # ------------------------------------------------------------------

    def _now(self):
        # Minuti dall'inizio del giorno 0 dell'episodio
        return self.start_minute + self.t

    def _hour(self):
        return (self._now() % MINUTES_PER_DAY) / 60.0

    def meal_components(self, carbs, sugars, protein, fat, fiber):
        # Scompone un pasto nelle sue curve di assorbimento: (nome, grammi, minuti al picco, tipo).
        # Usata sia dal simulatore sia da analisi_pasti.py, così le regole sono scritte in un solo posto.
        # Fibre e grassi rallentano l'assorbimento dei carboidrati complessi e ne abbassano il picco
        stretch = min(self.stretch_max, 1 + self.stretch_per_fat * fat + self.stretch_per_fiber * fiber)
        # Grassi e proteine: aumento ritardato (metodo di Varsavia)
        fpu = (4 * protein + 9 * fat) / 100
        return [
            ("zuccheri", sugars, self.theta_sugar, 'carbs'),
            ("carbo complessi", carbs - sugars, self.theta_complex * stretch, 'carbs'),
            ("grassi e proteine", fpu * self.fpu_carb_equiv, self.theta_fpu, 'fpu'),
        ]

    def fat_isf_reduction(self, fat_load):
        # Riduzione della sensibilità all'insulina dovuta ai grassi recenti (0.1 = -10%)
        return min(self.fat_resistance_max, self.fat_resistance * fat_load)

    def _start_meal(self, m):
        m['started'] = True
        carb_ratio = m['est_carbs'] / m['carbs']
        fpu_ratio = m['est_fpu'] / m['fpu']
        for _, grams, theta, kind in self.meal_components(m['carbs'], m['sugars'], m['protein'], m['fat'], m['fiber']):
            # Il paziente conosce i grammi solo con l'errore della sua stima
            est = grams * (fpu_ratio if kind == 'fpu' else carb_ratio)
            self.active_carbs.append(dict(grams=grams, est_grams=est, theta=theta, age=0.0, kind=kind))
        self.recent_fat.append(dict(grams=m['fat'], age=0.0))

    def _simulate_5min(self):
        # Avanza la fisiologia di 5 minuti. Restituisce True se è successo un evento che richiede una decisione.
        event = False
        now = self._now()
        day = self.days[min(now // MINUTES_PER_DAY, len(self.days) - 1)]

        # Annuncio e inizio dei pasti
        for m in self.meals[self.next_meal_idx:]:
            if m['announce'] > now:
                break
            if m['announce'] == now:
                event = True
            if m['time'] <= now and not m['started']:
                self._start_meal(m)
                event = True
        while self.next_meal_idx < len(self.meals) and self.meals[self.next_meal_idx]['started']:
            self.next_meal_idx += 1

        # Sensibilità all'insulina: varia ogni giorno e cala dopo pasti grassi
        fat_load = sum(f['grams'] * np.exp(-f['age'] / self.fat_resistance_minutes) for f in self.recent_fat)
        isf_eff = self.ISF * day['isf_mult'] * (1 - self.fat_isf_reduction(fat_load))

        # Microinfusore: la basale diversa dal normale equivale a insulina in più (o in meno) ogni 5 minuti
        if not self.pen_mode and self.basal_pct != 1.0:
            self.active_boluses.append({'dose': (self.basal_pct - 1.0) * self._basal_rate() * DT / 60, 'age': 0.0})

        # Effetto dell'insulina
        drop = 0.0
        if self.active_boluses:
            # Calcolo vettoriale su tutti i boli insieme (col microinfusore possono essere decine)
            doses = np.array([b['dose'] for b in self.active_boluses])
            ages = np.array([b['age'] for b in self.active_boluses])
            frac = insulin_on_board(ages, self.insulin_peak) - insulin_on_board(ages + DT, self.insulin_peak)
            drop = float(np.dot(doses, frac)) * isf_eff
            for b in self.active_boluses:
                b['age'] += DT
        self.active_boluses = [b for b in self.active_boluses if b['age'] < 360]

        # Effetto dei carboidrati (pasti, zuccheri rapidi, grassi e proteine)
        rise = 0.0
        for c in self.active_carbs:
            frac = absorbed_fraction(c['age'] + DT, c['theta']) - absorbed_fraction(c['age'], c['theta'])
            rise += c['grams'] * self.CR_factor * frac
            c['age'] += DT
        self.active_carbs = [c for c in self.active_carbs if absorbed_fraction(c['age'], c['theta']) < 0.995]
        for f in self.recent_fat:
            f['age'] += DT
        self.recent_fat = [f for f in self.recent_fat if f['age'] < 720]

        # Deriva (basale non perfetta, fegato): cambia lentamente, con memoria, più il fenomeno alba
        target = day['drift'] + (day['dawn'] if 3 <= self._hour() < 7 else 0.0)
        self.drift += self.drift_reversion * (target - self.drift) + self.np_random.normal(0, self.drift_noise_sd)

        self.gluco_level = float(np.clip(self.gluco_level + rise - drop + self.drift * DT / 60, 0, 600))

        # Sensore: glicemia vera più un rumore correlato nel tempo, valori tra 40 e 400 come il Libre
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

        # 1. Decodifica (valori reali)
        insulin_dose = take_insulin_idx * self.dose_step
        sugar_dose = take_sugar_idx * 15.0
        basal_pct = 1.0 if self.pen_mode else self.basal_levels[action[2]]

        # 2. Scudo di sicurezza
        requested_insulin = insulin_dose
        shield_active = False
        if self.safety_shield:
            requested = (insulin_dose, sugar_dose, basal_pct)
            insulin_dose, sugar_dose, basal_pct = self._shield(insulin_dose, sugar_dose, basal_pct)
            shield_active = (insulin_dose, sugar_dose, basal_pct) != requested
        self.basal_pct = 1.0 if self.pen_mode else basal_pct

        # Zucchero al massimo ogni 15 minuti (lo scudo rispetta già questa regola)
        if sugar_dose > 0 and self.minutes_since_sugar < self.sugar_min_gap:
            sugar_dose = 0.0

        # 3. Dose minima, e per le penne massimo giornaliero (con eccezione per le emergenze)
        extra_injection = False
        if insulin_dose > 0 and insulin_dose < self.min_dose - 1e-9:
            insulin_dose = 0.0
        if self.pen_mode and insulin_dose > 0:
            if self._injections_left() == 0:
                if self.cgm >= self.emergency_bg and self.minutes_since_bolus >= self.emergency_min_gap:
                    extra_injection = True
                else:
                    insulin_dose = 0.0

        # 4. Applicazione delle azioni
        if insulin_dose > 0:
            self.active_boluses.append({'dose': insulin_dose, 'age': 0.0})
            self.minutes_since_bolus = 0.0
            self.injection_times.append(self.t)
        if sugar_dose > 0:
            self.active_carbs.append(dict(grams=sugar_dose, est_grams=sugar_dose,
                                          theta=self.theta_rescue, age=0.0, kind='carbs'))
            self.minutes_since_sugar = 0.0

        # 5. Simulazione fino alla prossima decisione (o al primo evento)
        reward = -self.injection_cost if insulin_dose > 0 else 0.0
        reward -= self.sugar_cost * sugar_dose / 15.0
        if extra_injection:
            reward -= self.extra_injection_cost
        if shield_active:
            reward -= self.shield_penalty  # l'agente impara a non aver bisogno dello scudo
        terminated = False
        glucose_trace, cgm_trace, minute_trace = [], [], []
        elapsed = 0
        while True:
            event = self._simulate_5min()
            elapsed += DT
            glucose_trace.append(self.gluco_level)
            cgm_trace.append(self.cgm)
            minute_trace.append(self.t)
            self.gluco_arr.append(self.gluco_level)

            # Morte clinica
            if self.gluco_level < 20 or self.gluco_level >= 590:
                terminated = True
                reward = -100.0
                break
            reward += self._calculate_reward(self.gluco_level, self._trend_per_hour(), self._iob()) * DT / 60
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

        # 1. Niente insulina se la glicemia è bassa, o se sta scendendo in fretta.
        #    Col microinfusore la basale non può essere aumentata, e sotto 80 viene sospesa.
        if cgm < self.shield_min_bg or (cgm < self.shield_falling_bg and trend < -30):
            insulin_dose = 0.0
            basal_pct = 0.0 if cgm < self.shield_rescue_bg else min(basal_pct, 1.0)
        elif basal_pct > 1.0 and cgm < 120:
            basal_pct = 1.0

        # 2. L'insulina attiva non può superare quella che serve per i carboidrati previsti
        #    (in corso, annunciati, grassi e proteine) più la correzione, più un margine
        if insulin_dose > 0:
            now = self._now()
            pending = sum(m['est_carbs'] + m['est_fpu'] * self.fpu_carb_equiv
                          for m in self.meals[self.next_meal_idx:] if m['announce'] <= now and not m['started'])
            carbs = self._cob('carbs', estimated=True) + self._cob('fpu', estimated=True) + pending
            needed = carbs * self.CR_factor / self.ISF + max(0.0, cgm - 110.0) / self.ISF
            max_dose = max(0.0, needed + self.shield_margin - iob)
            insulin_dose = min(insulin_dose, np.floor(max_dose / self.dose_step + 1e-9) * self.dose_step)

        # 3. Zucchero automatico (al massimo ogni 15 minuti, come nella regola del 15-15):
        #    se la glicemia è bassa o scende in fretta, si stima dove arriverà con l'insulina attiva
        #    e i carboidrati in arrivo, e si danno da 15 a 45 g in proporzione al deficit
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

    def _calculate_reward(self, bg, trend, iob):
        # Reward per ora: viene moltiplicata per la durata del passo (5 minuti = 1/12)
        if self.reward_type == "risk":
            # Indice di rischio glicemico (Kovatchev): 0 a 112.5 mg/dL, cresce allo stesso modo in ipo e iper
            f = 1.509 * (np.log(max(bg, 1.0)) ** 1.084 - 5.381)
            return 2.0 - 10 * f ** 2 / 5

        # Obiettivo Clinico: Time in Range (70-180), ottimale 110.
        # Con "tight" l'obiettivo è il range stretto 70-140: campana più stretta e penalità già sopra 140
        tight = self.reward_type == "tight"
        width, hyper_from = (30.0, 140.0) if tight else (50.0, 180.0)

        # 1. Distanza dal target (Gaussiana)
        error = abs(bg - 110)
        r = np.exp(- (error / width)**2) * 2.0 # Max +2

        # 2. Penalità Ipo/Iper
        if bg < 70:
            r -= (70 - bg) * 0.2 # Ipo penalizzata pesantemente
        if bg > hyper_from:
            r -= (bg - hyper_from) * 0.05 # Iper penalizzata linearmente

        # 3. Penalità "Safety" su IOB
        # Se la glicemia sta scendendo o è bassa e c'è ancora molta insulina attiva,
        # andrò in ipoglicemia tra poco. DEVO penalizzare ORA.
        # Stima rozza della glicemia tra circa un'ora: conta anche i carboidrati in arrivo (in corso e già
        # annunciati), altrimenti un prebolo prima del pasto verrebbe scambiato per un'ipoglicemia in arrivo
        predicted_bg = bg + trend - (iob * self.ISF * 0.5)
        if self.predictive_carbs:
            predicted_bg += self._carbs_expected() * self.CR_factor * 0.5
        if predicted_bg < 50:
            r -= 2.0 # Penalità predittiva

        return r

    # ------------------------------------------------------------------
    # Osservazioni
    # ------------------------------------------------------------------

    def _iob(self):
        if not self.active_boluses:
            return 0
        doses = np.array([b['dose'] for b in self.active_boluses])
        ages = np.array([b['age'] for b in self.active_boluses])
        return float(np.dot(doses, insulin_on_board(ages, self.insulin_peak)))

    def _cob(self, kind='carbs', estimated=False):
        key = 'est_grams' if estimated else 'grams'
        return sum(c[key] * (1 - absorbed_fraction(c['age'], c['theta']))
                   for c in self.active_carbs if c['kind'] == kind)

    def _carbs_expected(self):
        # Carboidrati che il paziente sa che arriveranno (stimati): in corso, grassi e proteine, pasto annunciato
        now = self._now()
        pending = sum(m['est_carbs'] + m['est_fpu'] * self.fpu_carb_equiv
                      for m in self.meals[self.next_meal_idx:] if m['announce'] <= now and not m['started'])
        return self._cob('carbs', estimated=True) + self._cob('fpu', estimated=True) + pending

    def _basal_rate(self):
        # Basale normale del paziente in U/h, stimata dalla regola del 1800 (fabbisogno giornaliero = 1800 / ISF)
        # con la basale pari al 45% del fabbisogno
        return 0.45 * (1800.0 / self.ISF) / 24

    def _injections_left(self):
        recent = sum(1 for t in self.injection_times if self.t - t < MINUTES_PER_DAY)
        return max(0, self.max_injections_per_day - recent)

    def _trend_per_hour(self):
        # Variazione del sensore negli ultimi 15 minuti, riportata a mg/dL per ora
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
            self._iob() / 10.0,                              # Normalizzato su 10 U
            self._cob('carbs', estimated=True) / 100.0,      # Normalizzato su 100 g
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
        # Clipping per restare sempre dentro l'observation_space
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def observe(self):
        # Osservazione corrente: serve per chiedere all'agente una decisione in qualsiasi momento
        return self._get_obs()

    def render(self):
        pass

    def get_res(self):
        return self.rew_arr, self.gluco_arr


def load_agent(path, env=None):
    # Carica un modello PPO salvato, anche con una versione di numpy diversa da quella dell'addestramento.
    # Il file contiene, oltre ai pesi della rete, alcuni oggetti salvati con pickle (spazi, buffer
    # dell'addestramento) che dipendono dalla versione di numpy: qui vengono ricreati dall'ambiente.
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
