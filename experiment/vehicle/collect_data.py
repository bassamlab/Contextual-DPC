# MIT License

# Copyright (c) Julius Beerwerth

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Collect Data

Author: Julius Beerwerth
"""
from copy import deepcopy

import numpy as np
import gymnasium as gym
from f1tenth_gym.envs import F110Env
from f1tenth_gym.envs.track import Track
import time
import random
from pathlib import Path


def main():
    """
    Data collection script
    """
    # Parameters
    MEASUREMENT_NOISE = True
    position_std = 0.05
    velocity_std = 0.05
    heading_std = 0.01

    ## Setup save for data
    # Define the base filename and extension

    # Paths
    script_dir = Path(__file__).resolve().parent.parent
    repo_root = script_dir.parent
    data_dir = repo_root / "data/vehicle"
    data_dir.mkdir(parents=True, exist_ok=True)

    # File generation logic
    base_filename = "inputs_outputs"
    file_extension = ".csv"

    existing_files = list(data_dir.glob(f"{base_filename}*{file_extension}"))
    if existing_files:
        existing_numbers = [
            int(f.stem[len(base_filename):]) for f in existing_files
            if f.stem[len(base_filename):].isdigit()
        ]
        counter = max(existing_numbers) + 1
    else:
        counter = 1

    filename = f"{base_filename}{counter}{file_extension}"
    save_path = data_dir / filename

    # Parameters
    WIDTH, HEIGHT = 20, 20  # Screen size
    GRID_SIZE = 1  # Spacing between grid points

    # Generate x and y coordinates for a grid-like trajectory
    xs = []
    ys = []


    x, y = -WIDTH/2, -HEIGHT/2  # Start position
    direction = 1  # 1 moves right, -1 moves left

    for _ in range(HEIGHT // GRID_SIZE - 1):  # Number of rows
        for _ in range(WIDTH // GRID_SIZE - 1):  # Number of columns
            xs.append(x)
            ys.append(y)
            x += direction * GRID_SIZE  # Move horizontally
        y += GRID_SIZE  # Move down
        direction *= -1  # Reverse direction for zig-zag

    velxs = xs
    # create track from custom reference line
    track = Track.from_refline(x=xs, y=ys, velx=velxs)

    env: F110Env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": track,
            "num_agents": 1,
            "control_input": "accl",
            "observation_config": {"type": "dynamic_state"},
            "timestep": 0.01
        },
        render_mode=None,
    )

    # reset environment
    poses = np.array(
        [
            [
                0,
                0,
                0,
            ]
        ]
    )
    obs, info = env.reset(options={"poses": poses})
    done = False
    env.render()

    laptime = 0.0
    start = time.time()

    inputs = []
    outputs = []
    steer = 0.0

    i = 0
    while not done:
        if i%100 == 0:
            steer_mean = random.uniform(-0.4189,0.4189)
            vel_mean = random.uniform(4.0, 9.0)
        # calculate new action every 0.1 seconds instead of 0.01
        if i%10 == 0:
            #steerv, accl = planner.plan(obs["agent_0"])

            steerpos = random.gauss(steer_mean,0.1)
            vel = random.gauss(vel_mean,1.0)
            #if obs["agent_0"]["linear_vel_x"] > vel+0.3:
            #    accl = random.uniform(-3.0, 0.0)
            #elif obs["agent_0"]["linear_vel_x"] < vel-0.3:
            #    accl = random.uniform(0.0, 3.0)
            #else:
            #    accl = random.uniform(-3.0, 3.0)
            accl = np.clip((vel - obs["agent_0"]["linear_vel_x"]), -3.0, 3.0)
            steerv = np.clip((steerpos - obs["agent_0"]["delta"])/0.1, -np.pi, np.pi)


        #print(accl, steerv)


        true_obs, timestep, terminated, truncated, infos = env.step(
            np.array([[steerv, accl]])
        )
        obs = deepcopy(true_obs)
        if MEASUREMENT_NOISE:
            obs["agent_0"]["pose_x"] += np.random.normal(0.0, position_std)
            obs["agent_0"]["pose_y"] += np.random.normal(0.0, position_std)
            obs["agent_0"]["linear_vel_x"] += np.random.normal(0.0, velocity_std)
            obs["agent_0"]["pose_theta"] += np.random.normal(0.0, heading_std)

        if i % 10 == 0:
            if obs["agent_0"]["pose_theta"] > np.pi:
                pose_to_save = (-2*np.pi) + obs["agent_0"]["pose_theta"]
            elif obs["agent_0"]["pose_theta"] < -np.pi:
                pose_to_save = (2 * np.pi) + obs["agent_0"]["pose_theta"]
            else:
                pose_to_save = obs["agent_0"]["pose_theta"]
            inputs.append([accl, obs["agent_0"]["delta"]])
            outputs.append(
                [obs["agent_0"]["pose_x"], obs["agent_0"]["pose_y"], obs["agent_0"]["linear_vel_x"], pose_to_save])
            #inputs.append([accl, steerv])
            #outputs.append(
            #    [obs["agent_0"]["pose_x"], obs["agent_0"]["pose_y"], obs["agent_0"]["linear_vel_x"], pose_to_save, obs["agent_0"]["delta"]])

        #done = terminated or truncated
        laptime += timestep
        env.render()

        #print(
        #    "speed: {}, steer vel: {}, accl: {}".format(
        #        obs["agent_0"]["linear_vel_x"], steerv, accl
        #    )
        #)

        i += 1

        if laptime > 300:
            done = True

    print("Sim elapsed time:", laptime, "Real elapsed time:", time.time() - start)

    np.savetxt(save_path, np.concatenate((inputs, outputs), axis=1))


if __name__ == "__main__":
    main()
