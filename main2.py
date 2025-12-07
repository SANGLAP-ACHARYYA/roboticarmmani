import os
import numpy as np

import robosuite as suite
from robosuite import load_composite_controller_config
from robosuite.wrappers import GymWrapper

from td3_torch import Agent
from torch.utils.tensorboard import SummaryWriter


def make_env():
    """
    Create a robosuite Lift environment wrapped as a Gym-style env.
    Uses the BASIC composite controller config.
    """
    controller_config = load_composite_controller_config(
        controller="BASIC"     # composite controller type
    )

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=False,            # training: no GUI
        has_offscreen_renderer=False,  # no offscreen rendering needed
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=20,
    )

    env = GymWrapper(env)
    return env


if __name__ == "__main__":

    if not os.path.exists("tmp/td3"):
        os.makedirs("tmp/td3")

    env = make_env()

    # ----- TD3 hyperparameters -----
    alpha = 0.001
    beta = 0.001
    batch_size = 128
    layer1_size = 256
    layer2_size = 128

    agent = Agent(
        alpha=alpha,
        beta=beta,
        tau=0.005,
        input_dims=env.observation_space.shape,
        env=env,
        n_actions=env.action_space.shape[0],
        layer1_size=layer1_size,
        layer2_size=layer2_size,
        batch_size=batch_size,
    )

    writer = SummaryWriter("logs")
    n_games = 10000
    best_score = -np.inf
    score_history = []

    load_checkpoint = False  # set True only if you have saved models

    if load_checkpoint:
        agent.load_models()

    for i in range(n_games):
        # Gymnasium-style reset handling
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            observation, _ = reset_result
        else:
            observation = reset_result

        done = False
        score = 0.0

        while not done:
            action = agent.choose_action(observation)

            step_result = env.step(action)

            # Gymnasium vs Gym step handling
            if len(step_result) == 5:
                observation_, reward, terminated, truncated, info = step_result
                done_flag = terminated or truncated
            else:
                observation_, reward, done_flag, info = step_result

            agent.remember(observation, action, reward, observation_, done_flag)
            agent.learn()

            observation = observation_
            score += reward
            done = done_flag

        score_history.append(score)
        writer.add_scalar("Score", score, global_step=i)

        if len(score_history) > 100:
            avg_score = np.mean(score_history[-100:])
        else:
            avg_score = np.mean(score_history)

        if avg_score > best_score:
            best_score = avg_score
            agent.save_models()

        print(
            f"episode {i} | "
            f"score {score:.1f} | "
            f"avg_score {avg_score:.1f} | "
            f"best {best_score:.1f}"
        )

    env.close()
