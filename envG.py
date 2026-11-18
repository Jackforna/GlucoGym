import gymnasium as gym
from gymnasium import spaces
import numpy as np

class Gluco_env(gym.Env):

    def __init__(self, randomize_patient=True, episode_days=7):
        super(Gluco_env, self).__init__()

        # Se True, ad ogni reset viene estratto un paziente virtuale diverso (ISF e CR casuali)
        self.randomize_patient = randomize_patient
        # Durata massima di un episodio (1 step = 1 ora), oltre la quale l'episodio viene troncato
        self.max_steps = episode_days * 24
        self.steps = 0

        # --- AZIONI (Mantenute Discrete Multi-Dimensionali) ---
        # 0: Bolus Insulina (0-20 step). 1 step = 0.5 U. Max 10.0 U.
        # 1: Zucchero Rapido (0-3 step). 1 step = 15g.
        self.action_space = spaces.MultiDiscrete([21, 4])

        # --- OSSERVAZIONI ---
        # Per gestire il ritardo fisiologico, l'agente DEVE vedere lo stato nascosto:
        # 0: Glicemia Attuale (Normalizzata)
        # 1: Trend (Variazione rispetto allo step prima)
        # 2: IOB (Insulin On Board) - Quanta insulina è ancora attiva nel corpo
        # 3: COB (Carbs On Board) - Quanti carboidrati devo ancora digerire
        # 4: ISF del paziente (Normalizzato) - noto al paziente, serve per adattare le dosi
        # 5: CR del paziente (Normalizzato)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(6,), dtype=np.float32
        )

        self.state = [110, 0, 0]
        
        # --- PARAMETRI PAZIENTE VIRTUALE (Realistici) ---
        # ISF (Fattore Sensibilità): 1 U abbassa la glicemia di 40 mg/dL
        self.ISF = 40.0 
        # CR (Rapporto Carboidrati): 15g alzano la glicemia di 35 mg/dL (circa)
        self.CR_factor = 2.3 # mg/dL per grammo
        # Range dei pazienti virtuali estratti a ogni reset
        self.ISF_range = (25.0, 60.0)
        self.CR_range = (1.6, 3.2)
        # Basale necessaria: Il fegato produce ~10 mg/dL/h. Serve 0.25 U/h per coprirlo.
        self.liver_output = 10.0 
        self.ideal_basal = self.liver_output / (self.ISF / 4.0) # Approssimazione per step orario
        
        # Code fisiologiche
        self.active_boluses = [] 
        self.active_meals = []   
        self.active_sugar = []
        
        self.prev_gluco = 120.0
        self.rew_arr = []
        self.gluco_arr = []
        self.hour = 0

    def step(self, action):
        take_insulin_idx, take_sugar_idx = action

        # 1. Decodifica (Valori Reali)
        insulin_dose = take_insulin_idx * 0.5 
        sugar_dose = take_sugar_idx * 15.0     

        # 2. Stacking Azioni (Creazione eventi)
        if insulin_dose > 0:
            self.active_boluses.append({'amount': insulin_dose, 'hour_ago': 0})
            self.state[1] = insulin_dose
        
        if sugar_dose > 0:
            # Zucchero rapido (succo) viene assorbito velocemente ma non istantaneamente
            self.active_sugar.append({'amount': sugar_dose, 'hour_ago': 0, 'type': 'fast'})
            #self.active_meals.append({'amount': sugar_dose, 'hour_ago': 0, 'type': 'fast'})

        # 3. Generazione Pasti (Scenario Realistico)
        # Colazione (8:00), Pranzo (13:00), Cena (20:00) +/- varianza
        
        if self._should_eat_meal():
            # Carbo complessi (assorbimento lento)
            carbs = self.np_random.uniform(40, 100)
            self.active_meals.append({'amount': carbs, 'hour_ago': 0, 'type': 'slow'})
            self.state[2] = carbs
        
        # 4. SIMULAZIONE FISIOLOGICA (Il cuore del realismo)
        # Simuliamo step di 1 ora (o frazioni se necessario, qui semplifichiamo a step discreti)
        # Ma usiamo curve di farmacocinetica realistiche.

        # --- A. Produzione Epatica vs Basale ---
        # Il fegato alza la glicemia costantemente. La basale (qui assunta perfetta o gestita altrove) la abbassa.
        # Assumiamo che l'agente controlli solo i BOLI. La basale è fissa e copre il fegato.
        # Introduciamo un leggero "drift" (errore basale) casuale.
        basal_drift = self.np_random.uniform(-10, 10) #cambio della glicemia in un'ora
        self.gluco_level += basal_drift 

        # --- B. Curva Insulina (Novorapid/Humalog Model) ---
        # Durata azione: ~4-5 ore. Picco: 60-90 min.
        # Profilo discretizzato su 5 ore: [5%, 25%, 40%, 20%, 10%]
        # NOTA: Questo ritardo rende il training difficile ma realistico.
        insulin_curve = [0.05, 0.25, 0.40, 0.20, 0.10]
        
        total_iob = 0.0
        active_boluses_next = []
        
        for bolus in self.active_boluses:
            t = bolus['hour_ago'] # in ore
            dose = bolus['amount']
            
            # Calcolo IOB (quanto ne resta da assorbire in futuro)
            remaining_pct = sum(insulin_curve[t+1:]) if t+1 < len(insulin_curve) else 0
            total_iob += dose * remaining_pct
            
            # Effetto attuale
            if t < len(insulin_curve):
                # Quanto scende la glicemia: Dose * ISF * %curva
                drop = dose * self.ISF * insulin_curve[t]
                self.gluco_level -= drop
            
            bolus['hour_ago'] += 1
            if bolus['hour_ago'] <= len(insulin_curve):
                active_boluses_next.append(bolus)
        
        self.active_boluses = active_boluses_next

        if len(self.active_boluses) == 0:
            self.state[1] = 0

        # --- C. Curva Carboidrati ---
        # Fast (Zucchero): [60%, 40%] - 2 ore
        # Slow (Pasto): [10%, 30%, 40%, 20%] - 4 ore (Digestione lenta)
        fast_curve = [0.6, 0.4]
        slow_curve = [0.1, 0.3, 0.4, 0.2]

        total_cob = 0.0
        active_meals_next = []
        active_sugar_next = []

        for meal in self.active_meals:
            t = meal['hour_ago']
            grams = meal['amount']
            curve = fast_curve if meal['type'] == 'fast' else slow_curve
            
            remaining_pct = sum(curve[t+1:]) if t+1 < len(curve) else 0
            total_cob += grams * remaining_pct
            
            if t < len(curve):
                # Quanto sale la glicemia
                rise = grams * self.CR_factor * curve[t]
                self.gluco_level += rise
            
            meal['hour_ago'] += 1
            if meal['hour_ago'] <= len(curve):
                active_meals_next.append(meal)

        for sugar in self.active_sugar:
            t = sugar['hour_ago']
            grams = sugar['amount']
            curve = fast_curve
            remaining_pct = sum(curve[t+1:]) if t+1 < len(curve) else 0
            total_cob += grams * remaining_pct
            
            if t < len(curve):
                # Quanto sale la glicemia
                rise = grams * self.CR_factor * curve[t]
                self.gluco_level += rise
            
            sugar['hour_ago'] += 1
            if sugar['hour_ago'] <= len(curve):
                active_sugar_next.append(sugar)
        
        self.active_meals = active_meals_next
        self.active_sugar = active_sugar_next

        if len(self.active_meals) == 0:
            self.state[2] = 0

        # Clipping e Trend
        self.gluco_level = np.clip(self.gluco_level, 0, 600)
        self.state[0] = self.gluco_level
        trend = self.gluco_level - self.prev_gluco
        self.prev_gluco = self.gluco_level
        self.hour = (self.hour + 1) % 24
        self.steps += 1

        # 5. REWARD FUNCTION (Adattata al ritardo)
        terminated = False
        truncated = self.steps >= self.max_steps
        
        # Morte Clinica
        if self.gluco_level < 20 or self.gluco_level >= 590:
            terminated = True
            reward = -100.0
        else:
            reward = self._calculate_reward(self.gluco_level, trend, total_iob)
            # Costo azione (piccolo)
            if insulin_dose > 0: reward -= 0.1

        self.rew_arr.append(reward)
        self.gluco_arr.append(self.gluco_level)
        
        info = {
            'glucose': self.gluco_level,
            'insulin': insulin_dose,
            'sugar': sugar_dose,
            'iob': total_iob,
            'cob': total_cob,
            'hour': self.hour,
        }

        return self._get_obs(total_iob, total_cob, trend), float(reward), terminated, truncated, info

    def _should_eat_meal(self):
        # Generatore pasti probabilistico basato sull'ora
        h = self.hour
        prob = 0.0
        if 7 <= h < 9: prob = 0.2 # Colazione
        elif h == 9: prob = 1
        elif 12 <= h < 14: prob = 0.2 # Pranzo
        elif h == 14: prob = 1
        elif 19 <= h < 21: prob = 0.2 # Cena
        elif h == 21: prob = 1
        
        # Evita di mangiare se c'è già un pasto attivo (per non sovrapporre troppo nel training)
        if len(self.active_meals) > 0:
            prob = 0.0
            
        return self.np_random.random() < prob

    def _calculate_reward(self, bg, trend, iob):
        # Obiettivo Clinico: Time in Range (70-180), ottimale 110.
        
        # 1. Distanza dal target (Gaussiana)
        error = abs(bg - 110)
        r = np.exp(- (error / 50.0)**2) * 2.0 # Max +2
        
        # 2. Penalità Ipo/Iper
        if bg < 70: 
            r -= (70 - bg) * 0.2 # Ipo penalizzata pesantemente
        if bg > 180:
            r -= (bg - 180) * 0.05 # Iper penalizzata linearmente
            
        # 3. Penalità "Safety" su IOB (CRUCIALE per realismo)
        # Se la glicemia sta scendendo o è bassa, E ho ancora molta insulina attiva,
        # significa che andrò in ipoglicemia tra 1 ora. DEVO penalizzare ORA.
        predicted_bg = bg + trend - (iob * self.ISF * 0.5) # Stima rozza futura
        if predicted_bg < 50:
            r -= 2.0 # Penalità predittiva
            
        return r

    def _get_obs(self, iob, cob, trend):
        # Normalizzazione: Centrato su 110, diviso per 200 (range fisiologico)
        obs_gluco = (self.gluco_level - 110.0) / 200.0
        obs_trend = trend / 50.0
        obs_iob = iob / 10.0 # Normalizzato su 10U
        obs_cob = cob / 100.0 # Normalizzato su 100g
        obs_isf = (self.ISF - 40.0) / 20.0
        obs_cr = (self.CR_factor - 2.3) / 1.0

        obs = np.array([obs_gluco, obs_trend, obs_iob, obs_cob, obs_isf, obs_cr], dtype=np.float32)
        # Clipping per restare sempre dentro l'observation_space
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.randomize_patient:
            self.ISF = self.np_random.uniform(*self.ISF_range)
            self.CR_factor = self.np_random.uniform(*self.CR_range)
        self.steps = 0
        self.hour = int(self.np_random.integers(0, 24))
        self.gluco_level = self.np_random.uniform(100, 160)
        self.prev_gluco = self.gluco_level
        self.active_boluses = []
        self.active_meals = []
        self.active_sugar = []
        #self.rew_arr = []
        #self.gluco_arr = []
        return self._get_obs(0,0,0), {}

    def render(self):
        pass

    def get_res(self):
        return self.rew_arr, self.gluco_arr