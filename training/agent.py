import numpy as np
if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from glucogym.env import Gluco_env
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import ProgressBarCallback
import os
os.environ["TQDM_DISABLE_RICH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def main():
    env = Gluco_env()
    check_env(env, warn=True)

    model = PPO("MlpPolicy", env, verbose=0, seed=0, gamma=0.995)
    model.learn(total_timesteps=3000000, progress_bar=ProgressBarCallback())
    model.save("ppo_model")

    window_size = 500

    rewards, gluco_levels = env.get_res() # values returned by the environment

    rewards_smooth = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')

    fig = plt.figure(figsize=(14,10))
    fig.subplots_adjust(hspace=0.5)  # Adds space between the plots
    plt.subplot(2,1,1)
    plt.plot(rewards, color='blue', alpha=0.15, linewidth=1, label="Rewards (raw)")
    plt.plot(rewards_smooth, color='blue', linewidth=2.5, label="Rewards (smoothed)")
    plt.title("Rewards")
    plt.xlabel("Time (steps)")
    plt.ylabel("Reward value")
    plt.grid(True)
    plt.legend()

    gluco_smooth = np.convolve(gluco_levels, np.ones(window_size)/window_size, mode='valid')

    # Glucose curve
    plt.subplot(2,1,2)
    plt.plot(gluco_levels, color='blue', alpha=0.15, linewidth=1, label="Glucose (raw)")
    plt.plot(gluco_smooth, color='blue', linewidth=2.5, label="Glucose (smoothed)")
    plt.ylim(0, 400)  # Y-axis limits
    plt.axhspan(70, 180, color="green", alpha=0.15) # Green zone (70–180 mg/dL)
    plt.axhline(70, color="red", linestyle="--", linewidth=1)
    plt.axhline(250, color="red", linestyle="--", linewidth=1) # Red dashed lines for hypo/hyper
    plt.xlabel("Time (steps)")
    plt.ylabel("Glucose [mg/dL]")
    plt.title("Glucose Levels Over Time")
    plt.grid(True, alpha=0.3)
    plt.legend()


    plt.show()
    env.close()
    
if __name__ == "__main__":
    main()
