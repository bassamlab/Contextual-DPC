import logging
import os
from collections import deque

import numpy as np
import gymnasium as gym
import time
import matplotlib.pyplot as plt
import pandas as pd
from copy import deepcopy
from f1tenth_gym.envs import F110Env

import imageio  # NEW: for writing MP4
import pygame   # NEW: to grab frames from the Pygame surface (human/human_fast)

from controller.base.dpc import dpc_data
from controller.vehicle_dpc.configs import VehicleDPCConfig
from controller.vehicle_dpc.vehicle_dpc import VehicleDPC
from controller.vehicle_dpc.kinematic_mpc import KineamticMPCPlanner
from controller.data_processing import read_data, make_input_output_matrices
from scenario.vehicle.sao_paolo import SaoPaolo
from simulation.vehicle.roboracer_config import RoboRacerConfig
from util.visualize import render_waypoints, render_local_plan, render_mpc_sol

logger = logging.getLogger(__name__)

def run(sim_config=RoboRacerConfig, planner_config=VehicleDPCConfig()):
    # read sim config
    duration_sec = sim_config.duration_sec
    sensor_noise = sim_config.sensor_noise
    position_std = sim_config.position_noise_std
    velocity_std = sim_config.velocity_noise_std
    heading_std = sim_config.heading_noise_std
    render_mode = sim_config.render_mode
    track = sim_config.track
    initial_position = sim_config.initial_position
    planner_type = sim_config.planner_type
    num_agents = sim_config.num_agents
    seed = sim_config.seed
    sim_freq_hz = sim_config.sim_freq_hz
    plan_freq_hz = sim_config.planner_freq_hz

    # read planner config
    initialization_horizon = planner_config.INITIALIZATION_HORIZON
    num_inputs = planner_config.NUM_INPUTS
    num_outputs = planner_config.NUM_OUTPUTS
    num_traj = planner_config.NUM_TRAJ
    sampling = planner_config.SAMPLING
    control_affine = planner_config.CONTROL_AFFINE
    Qk = planner_config.Q_K


    if getattr(sim_config, "headless", False):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    # Video config
    video_path = getattr(sim_config, "video_path", None)
    video_fps = int(getattr(sim_config, "video_fps", 60))

    # Read data
    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/vehicle')
                         if f.startswith('inputs_outputs') and f.endswith('.csv')]
    data = read_data(f'data/vehicle/inputs_outputs{max(numbers_filenames)}.csv')
    # Perturb initial position
    rng = np.random.default_rng(seed)
    initial_position = initial_position + rng.normal(loc=0.0, scale=[0.5, 0.5, 0.2], size=(1, 3))

    # Initialize planner
    if planner_type == "mpc":
        planner = KineamticMPCPlanner(track=track, debug=False)
    elif planner_type == "dpc":
        planner = VehicleDPC(track, data, planner_config)
    else:
        logger.error("Unknown planner type: {}".format(planner_type))

    ### Create env
    env: F110Env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": track,
            "num_agents": num_agents,
            "control_input": "accl",
            "observation_config": {"type": "dynamic_state"},
        },
        render_mode=render_mode,
    )

    # Configure env
    if render_mode in {"human_fast", "human"}:
        env.unwrapped.add_render_callback(lambda scene, **kwargs: render_waypoints(planner, scene))
        env.unwrapped.add_render_callback(lambda scene, **kwargs: render_local_plan(planner, scene))
        env.unwrapped.add_render_callback(lambda scene, **kwargs: render_mpc_sol(planner, scene))

    # Configure video settings
    traj_xy = []  # list of (x,y) in world coords
    if render_mode in {"human_fast", "human"}:
        def render_measured(scene, **kwargs):
            # Many F1TENTH renderers expose scene.draw_polyline in world coords.
            # Fall back silently if not available.
            if hasattr(scene, "draw_polyline") and len(traj_xy) > 1:
                # draw last 2000 points to keep it light
                scene.draw_polyline(traj_xy[-2000:], color=(0, 255, 0), width=2)
        env.unwrapped.add_render_callback(render_measured)

    writer = None
    sec_per_frame = 1.0 / max(1, video_fps)
    time_accum = 0.0
    if video_path:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        writer = imageio.get_writer(
            video_path,
            fps=video_fps,
            format="FFMPEG",
            codec="libx264",
            pixelformat="yuv420p",
            ffmpeg_params=["-preset", "veryfast", "-crf", "23"],
        )

    obs, _ = env.reset(options={"poses": initial_position})
    env.render()



    # Helpers to capture frames from either mode
    def _capture_from_rgb_array():
        # For render_mode='rgb_array'
        frame = env.render()
        if frame is None:
            return None
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr
        return None

    def _capture_from_pygame_surface():
        # For render_mode='human' or 'human_fast' (headless via SDL dummy allowed)
        if not pygame.display.get_init():
            return None
        surf = pygame.display.get_surface()
        if surf is None:
            return None
        arr = pygame.surfarray.array3d(surf)  # (W,H,3)
        frame = np.transpose(arr, (1, 0, 2)).copy()  # -> (H,W,3)
        return frame

    def _maybe_write_frame(frame, timestep):
        # append frames at ~video_fps using timestep accumulation
        nonlocal time_accum
        if writer is None:
            return
        time_accum += float(timestep)
        if time_accum >= sec_per_frame and frame is not None:
            writer.append_data(frame)
            time_accum -= sec_per_frame

    initial_inputs = [
        deque(maxlen=initialization_horizon)
        for _ in range(num_inputs)
    ]
    initial_outputs = [
        deque(maxlen=initialization_horizon)
        for _ in range(planner_config.NUM_OUTPUTS)
    ]

    ### Run the simulation
    state_keys = ["pose_x", "pose_y", "linear_vel_x", "pose_theta"]
    laptime, i = 0.0, 0
    tracking_error, prediction_error, computation_time, trajectory = [], [], [], []
    measurements = [[], [], [], []]
    references = [[], [], [], []]
    condition_values = []
    smin = []
    mpc_pred_x = mpc_pred_y = mpc_ref_x = mpc_ref_y = mpc_ref_v = mpc_ref_yaw = None


    steerv = 0.0
    accl = 3.0
    for init_counter in range(initialization_horizon):
        true_obs, timestep, terminated, truncated, _ = env.step(np.array([[steerv, accl]]))
        obs = true_obs
        for i, key in enumerate(state_keys):
            initial_outputs[i].append(obs["agent_0"][key])

        if control_affine:
            # Treat accl and delta as additional outputs
            initial_outputs[4].append(accl)
            initial_outputs[5].append(obs["agent_0"]["delta"])

            # Build inputs as *differences* of these outputs once we have at least 2 samples
            if len(initial_outputs[4]) >= 2:
                for inp_idx, out_idx in enumerate((4, 5)):
                    current = initial_outputs[out_idx][-1]
                    previous = initial_outputs[out_idx][-2]
                    initial_inputs[inp_idx].append(current - previous)
        else:
            # Non–control-affine: inputs are the raw accl and delta
            initial_inputs[0].append(accl)
            initial_inputs[1].append(obs["agent_0"]["delta"])

    for i in range(0, int(duration_sec * sim_freq_hz)):
        if i % (sim_freq_hz / plan_freq_hz) == 0:
            if all(v is not None for v in [mpc_pred_x, mpc_pred_y, mpc_ref_x, mpc_ref_y]):
                mpc_meas_x = true_obs["agent_0"]["pose_x"]
                mpc_meas_y = true_obs["agent_0"]["pose_y"]
                mpc_meas_v = true_obs["agent_0"]["linear_vel_x"]
                mpc_meas_yaw = true_obs["agent_0"]["pose_theta"]
                if mpc_meas_yaw > np.pi:
                    mpc_meas_yaw = (-2 * np.pi) + mpc_meas_yaw
                elif mpc_meas_yaw < -np.pi:
                    mpc_meas_yaw = (2 * np.pi) + mpc_meas_yaw
                measurements[0].append(mpc_meas_x)
                measurements[1].append(mpc_meas_y)
                measurements[2].append(mpc_meas_v)
                measurements[3].append(mpc_meas_yaw)
                references[0].append(mpc_ref_x[1])
                references[1].append(mpc_ref_y[1])
                references[2].append(mpc_ref_v[1])
                references[3].append(mpc_ref_yaw[1])
                condition_values.append(diagnostics["condition_number"])
                smin.append(diagnostics["min_singular_value"])
            for i, key in enumerate(state_keys):
                initial_outputs[i].append(obs["agent_0"][key])

            if control_affine:
                # Treat accl and delta as additional outputs
                initial_outputs[4].append(accl)
                initial_outputs[5].append(obs["agent_0"]["delta"])

                # Build inputs as *differences* of these outputs once we have at least 2 samples
                if len(initial_outputs[4]) >= 2:
                    for inp_idx, out_idx in enumerate((4, 5)):
                        current = initial_outputs[out_idx][-1]
                        previous = initial_outputs[out_idx][-2]
                        initial_inputs[inp_idx].append(current - previous)
            else:
                # Non–control-affine: inputs are the raw accl and delta
                initial_inputs[0].append(accl)
                initial_inputs[1].append(obs["agent_0"]["delta"])
            start_time = time.time()
            steerv, accl, mpc_ref_x, mpc_ref_y, mpc_ref_v, mpc_ref_yaw, mpc_pred_x, mpc_pred_y, _, _, diagnostics = planner.plan(obs["agent_0"], initial_inputs, initial_outputs)
            computation_time.append(time.time() - start_time)

        true_obs, timestep, terminated, truncated, _ = env.step(np.array([[steerv, accl]]))
        obs = deepcopy(true_obs)
        if sensor_noise:
            obs["agent_0"]["pose_x"] += rng.normal(0.0, position_std)
            obs["agent_0"]["pose_y"] += rng.normal(0.0, position_std)
            obs["agent_0"]["linear_vel_x"] += rng.normal(0.0, velocity_std)
            obs["agent_0"]["pose_theta"] += rng.normal(0.0, heading_std)

        # record measured trajectory (for overlay via render callback)
        traj_xy.append((obs["agent_0"]["pose_x"], obs["agent_0"]["pose_y"]))
        trajectory.append((obs["agent_0"]["pose_x"], obs["agent_0"]["pose_y"]))



        done = terminated or truncated
        laptime += timestep

        # Always ask the env to render; in human/human_fast this draws track & callbacks.
        env.render()

        # Capture frame according to the selected render_mode
        frame = None
        if render_mode == "rgb_array":
            # Note: rgb_array may NOT include map overlays in some builds
            frame = _capture_from_rgb_array()
        elif render_mode in {"human", "human_fast"}:
            # Uses Pygame surface — includes map + overlays + measured trajectory callback
            frame = _capture_from_pygame_surface()

        _maybe_write_frame(frame, timestep)

    # Close writer if used
    if writer is not None:
        try:
            writer.close()
            print(f"[video] saved to: {video_path}")
        except Exception as e:
            print(f"[video] writer close failed: {e}")

    ref = np.array(references).T
    meas = np.array(measurements).T
    error = meas - ref
    weighted_error = np.linalg.norm(error @ Qk[:4, :4], axis=1)
    error = np.linalg.norm(error, axis=1)

    results = {
        "num_traj": planner_config.NUM_TRAJ,
        "sampling": str(sampling),
        "measurements": meas.tolist(),
        "references": ref.tolist(),
        "output_weights": np.array(Qk).tolist(),
        "errors": error.tolist(),
        "weighted_errors": weighted_error.tolist(),
        "comp_times": [float(x) for x in computation_time],
        "laptime": float(laptime),
        "condition_values": [x for x in condition_values],
        "minimum_singular_values": [x for x in smin],
        "seed": int(seed) if seed is not None else None,
    }

    return results


if __name__ == "__main__":
    run()