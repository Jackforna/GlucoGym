import numpy as np
if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import Gluco_env, load_agent
import matplotlib.pyplot as plt

# Load the saved model
model = load_agent("ppo_model")  # works with any numpy version

# Create a new environment for testing (90 days, random patient but reproducible thanks to the seed)
env_test = Gluco_env(episode_days=90)
obs, _ = env_test.reset(seed=42)
print(f"Test patient: ISF {env_test.ISF:.1f} mg/dL per U, CR {env_test.CR_factor:.2f} mg/dL per g")
env_test.randomize_patient = False  # on reset, keep the same patient

print("\n--- 90-day test ---")

glucose_history = []
ranges = [0, 0, 0, 0, 0]
decisions = 0

# Decisions have variable intervals: glucose is read from the 5-minute trace of each step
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

print(f"Agent decisions: {decisions} (one every {90 * 24 * 60 / decisions:.0f} minutes on average)")

fig1 = plt.figure(figsize=(14,10))
plt.plot(np.arange(len(glucose_history)) * 5 / 60, glucose_history, color='blue', linewidth=1, label="Glucose")
plt.ylim(0, 400)  # Y-axis limits
plt.axhspan(70, 180, color="green", alpha=0.15) # Green zone (70–180 mg/dL)
plt.axhline(70, color="red", linestyle="--", linewidth=1)
plt.axhline(250, color="red", linestyle="--", linewidth=1) # Red dashed lines for hypo/hyper
plt.xlabel("Time (hours)")  # one point every 5 minutes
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
    
    # Compute the percentages
total_steps = sum(ranges)
percentages = [(val / total_steps) * 100 for val in ranges]
    
    # Standard colours for diabetes management
colors = ['#8b0000', '#ff4500', '#2ecc71', '#f39c12', '#e74c3c']

fig2 = plt.figure(figsize=(10, 6))
bars = plt.bar(labels, percentages, color=colors, edgecolor='black', alpha=0.8)

    # Write the percentages above the bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.title('Time in Range (TIR) - 90-day analysis', fontsize=14)
plt.ylabel('Percentage of time (%)')
plt.ylim(0, max(percentages) + 15) # Extra space for the labels
plt.grid(axis='y', linestyle='--', alpha=0.7)
    
plt.tight_layout()


plt.show()

print("\nTest completed.")