# test3.py
import time
import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper
# from td3_torch import Agent  # Uncomment when ready for TD3

# Load the controller config FIRST (this is required for custom controllers)
from robosuite.controllers import load_composite_controller_config
controller_config = load_composite_controller_config(controller="JOINT_VELOCITY")

# Create the environment with controller_configs (plural!)
env = suite.make(
    "Lift",                          # env_name
    robots="Panda",                  # robots
    controller_configs=controller_config,  # ← THIS IS THE KEY FIX (dict, not string "controller")
    has_renderer=True,               # GUI window
    has_offscreen_renderer=False,
    use_camera_obs=False,            # No camera obs (faster)
    horizon=500,                     # Max steps
    control_freq=20,                 # Hz
    render_camera="frontview",
    reward_shaping=True,             # Dense rewards for RL
)

env = GymWrapper(env)

print("Environment created! Obs shape:", env.observation_space.shape)
print("Action shape:", env.action_space.shape)

# Example loop (random actions for testing)
obs, _ = env.reset()
done = False
score = 0
step = 0

while not done and step < 1000:
    action = env.action_space.sample()  # Random action (replace with agent.choose_action(obs) for TD3)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    score += reward
    obs = next_obs
    step += 1

    env.render()  # Update the window
    time.sleep(1 / 50.0)  # 50 FPS, smooth viewing

print(f"Test episode done | Steps: {step} | Score: {score:.2f}")

env.close()