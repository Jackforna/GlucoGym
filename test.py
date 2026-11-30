import numpy as np
from env import Gluco_env, load_agent
import matplotlib.pyplot as plt

# Carica il modello salvato
model = load_agent("ppo_model")  # funziona con qualsiasi versione di numpy

# Crea nuovo environment per test (30 giorni, paziente casuale ma riproducibile grazie al seed)
env_test = Gluco_env(episode_days=90)
obs, _ = env_test.reset(seed=42)
print(f"Paziente di test: ISF {env_test.ISF:.1f} mg/dL per U, CR {env_test.CR_factor:.2f} mg/dL per g")
env_test.randomize_patient = False  # in caso di reset si resta sullo stesso paziente

print("\n--- Test di 30 giorni ---")

glucose_history = []
ranges = [0, 0, 0, 0, 0]
decisions = 0

# Le decisioni hanno intervalli variabili: la glicemia si legge dalla traccia a 5 minuti di ogni passo
while len(glucose_history) < 90 * 24 * 12:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, trunc, info = env_test.step(action)
    decisions += 1
    if done or trunc:
        obs, _ = env_test.reset()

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

print(f"Decisioni dell'agente: {decisions} (una ogni {90 * 24 * 60 / decisions:.0f} minuti in media)")

fig1 = plt.figure(figsize=(14,10))
plt.plot(np.arange(len(glucose_history)) * 5 / 60, glucose_history, color='blue', linewidth=1, label="Glucose")
plt.ylim(0, 400)  # Limiti asse Y
plt.axhspan(70, 180, color="green", alpha=0.15) # Zona verde (70–180 mg/dL)
plt.axhline(70, color="red", linestyle="--", linewidth=1)
plt.axhline(250, color="red", linestyle="--", linewidth=1) # Linee rosse tratteggiate per ipo/iper
plt.xlabel("Time (hours)")  # un punto ogni 5 minuti
plt.ylabel("Glucose [mg/dL]")
plt.title("Glucose Levels Over Time")
plt.grid(True, alpha=0.3)
plt.legend()

labels = [
        'Very Low\n(<55)', 
        'Low\n(55-70)', 
        'In Range\n(70-180)', 
        'High\n(180-220)', 
        'Very High\n(>220)'
    ]
    
    # Calcolo delle percentuali
total_steps = sum(ranges)
percentages = [(val / total_steps) * 100 for val in ranges]
    
    # Colori standard per la gestione del diabete
colors = ['#8b0000', '#ff4500', '#2ecc71', '#f39c12', '#e74c3c']

fig2 = plt.figure(figsize=(10, 6))
bars = plt.bar(labels, percentages, color=colors, edgecolor='black', alpha=0.8)

    # Aggiunta delle percentuali scritte sopra le barre
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.title('Time in Range (TIR) - Analisi Mensile', fontsize=14)
plt.ylabel('Percentuale del tempo (%)')
plt.ylim(0, max(percentages) + 15) # Spazio extra per le etichette
plt.grid(axis='y', linestyle='--', alpha=0.7)
    
plt.tight_layout()


plt.show()

print("\nTest completato.")