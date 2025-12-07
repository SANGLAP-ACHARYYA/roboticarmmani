import time
import numpy as np

import robosuite as suite
from robosuite import load_composite_controller_config
from robosuite.wrappers import GymWrapper

from td3_torch import Agent   # your TD3 implementation


def make_env():
    """
    Create a robosuite Lift environment wrapped as a Gym-style env.
    Uses the BASIC composite controller config.
    """
    # Load composite controller config (BASIC = default, safe choice)
    controller_config = load_composite_controller_config(
        controller="BASIC"     # composite controller type
    )

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=True,             # show window
        has_offscreen_renderer=False,  # no offscreen renderer
        use_camera_obs=False,
        horizon=200,
        render_camera="frontview",
        reward_shaping=True,
        control_freq=20,
    )

    # Wrap into Gym-style env
    env = GymWrapper(env)
    return env


def main():
    env = make_env()

    # ----- TD3 Agent Hyperparameters -----
    alpha = 0.001
    beta = 0.001
    batch_size = 128
    layer1_size = 256
    layer2_size = 128

    input_dims = env.observation_space.shape
    n_actions = env.action_space.shape[0]

    agent = Agent(
        alpha=alpha,
        beta=beta,
        tau=0.005,
        input_dims=input_dims,
        env=env,
        n_actions=n_actions,
        layer1_size=layer1_size,
        layer2_size=layer2_size,
        batch_size=batch_size,
        noise=0.05,
    )

    n_games = 5
    best_score = -np.inf
    score_history = []
    load_checkpoint = False   # set True if you actually have saved models

    if load_checkpoint:
        agent.load_models()

    for i in range(n_games):
        # -------- reset() handling (Gym vs Gymnasium style) --------
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            # Gymnasium-style: obs, info
            observation, _ = reset_result
        else:
            # Old Gym-style: obs only
            observation = reset_result

        done = False
        score = 0.0

        while not done:
            # 👇 render every step so you can see motion
            env.render()

            # For evaluation: deterministic actions
            action = agent.choose_action(observation, validation=True)

            # -------- step() handling (Gym vs Gymnasium style) --------
            step_result = env.step(action)

            if len(step_result) == 5:
                # Gymnasium-style: obs, reward, terminated, truncated, info
                observation_, reward, terminated, truncated, info = step_result
                done_flag = bool(terminated or truncated)
            else:
                # Gym-style: obs, reward, done, info
                observation_, reward, done_flag, info = step_result

            score += reward
            observation = observation_
            done = done_flag

            # Slow down a bit so you can see it
            time.sleep(0.02)

        score_history.append(score)
        avg_score = np.mean(score_history[-10:])

        print(
            f"Episode {i + 1}/{n_games} | "
            f"Score: {score:.2f} | "
            f"Avg(10): {avg_score:.2f}"
        )

        if score > best_score:
            best_score = score

    env.close()
    print("Best score over all episodes:", best_score)


if __name__ == "__main__":
    main()
