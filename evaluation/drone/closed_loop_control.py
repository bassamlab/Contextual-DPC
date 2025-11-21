import argparse
import os
import time
from collections import deque
from copy import deepcopy

import numpy as np
import pybullet as p
import imageio as iio  # minimal addition for headless/high-res capture
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync, str2bool

from scenario.drone.figure_8 import figure_8
from simulation.drone.pybullet_drone_config import PybulletDroneConfig
from controller.data_processing import read_data
from controller.drone.configs import DroneDPCConfig
from controller.drone.drone_attitude_controller import DroneAttitudeController
from controller.drone.drone_dpc import DroneDPC
from controller.drone.drone_position_controller import DronePositionController


def run(sim_config=PybulletDroneConfig(), planner_config=DroneDPCConfig()):
    # read config
    seed = sim_config.seed
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    duration_sec = sim_config.duration_sec
    colab = sim_config.colab
    output_folder = sim_config.output_folder

    drone = sim_config.drone_model
    num_drones: int = sim_config.num_drones
    physics = sim_config.physics
    initial_position = sim_config.initial_position
    initial_orientation = sim_config.initial_orientation
    obstacles = sim_config.obstacles

    sim_freq_hz: int = sim_config.sim_freq_hz
    control_freq_hz = sim_config.control_freq_hz
    plan_freq_hz = sim_config.planner_freq_hz

    planner_type = sim_config.planner

    gui = sim_config.gui
    user_debug_gui = sim_config.user_debug_gui
    record_vision = sim_config.record_vision
    plot_ref = sim_config.plot_ref
    plot_pred = False
    logging = sim_config.logging

    sensor_noise = sim_config.sensor_noise
    wind_noise = sim_config.wind_noise
    position_noise_std = sim_config.position_noise_std
    orientation_noise_std = sim_config.orientation_noise_std
    velocity_noise_std = sim_config.velocity_noise_std
    wind_noise_std = sim_config.wind_noise_std

    # --- Minimal additions: optional video controls ---
    video_path = getattr(sim_config, "video_path", None)
    video_size = getattr(sim_config, "video_size", None)  # (W, H) => enables offscreen capture
    video_fps = int(getattr(sim_config, "video_fps", 60))

    # Centered at [0, 0, 1] with ±0.1m noise
    initial_position = initial_position + np.random.uniform(-0.1, 0.1, size=(1, 3))

    # Small rotational noise (±5 degrees = ~0.087 rad)
    initial_orientation = initial_orientation + np.random.uniform(-0.0174533, 0.0174533, size=(1, 3))
    initial_orientation[0, 2] = 0

    #### Initialize a trajectory ######################
    waypoints = figure_8()
    wp_counter = 0

    # Read data
    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                         if f.startswith('inputs_outputs') and f.endswith('.csv')]
    data = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')

    # Initialize planner
    if planner_type == "dpc":
        planner = DroneDPC(waypoints, data, planner_config)

    num_inputs = planner_config.NUM_INPUTS
    num_outputs = planner_config.NUM_OUTPUTS
    initialization_horizon = planner_config.INITIALIZATION_HORIZON
    control_affine = planner_config.CONTROL_AFFINE

    # Initialize initial inputs and outputs
    initial_inputs = []
    initial_outputs = []
    last_two_inputs = []
    for i in range(num_inputs):
        initial_inputs.append(deque(maxlen=initialization_horizon))
    for i in range(num_outputs):
        initial_outputs.append(deque(maxlen=initialization_horizon))
    for i in range(num_inputs):
        last_two_inputs.append(deque(maxlen=2))

    #### Create the environment ################################
    env = CtrlAviary(drone_model=drone,
                     num_drones=num_drones,
                     initial_xyzs=initial_position,
                     initial_rpys=initial_orientation,
                     physics=physics,
                     neighbourhood_radius=10,
                     pyb_freq=sim_freq_hz,
                     ctrl_freq=control_freq_hz,
                     gui=gui,
                     record=record_vision,
                     obstacles=obstacles,
                     user_debug_gui=user_debug_gui
                     )

    if gui:
        p.resetDebugVisualizerCamera(
            cameraDistance=1.125,  # distance from the target
            cameraYaw=45,          # rotation around z-axis
            cameraPitch=-30,       # tilt down (negative looks downward)
            cameraTargetPosition=[0, 0, 0.75]  # point the camera looks at
        )

    #### Obtain the PyBullet Client ID from the environment ####
    PYB_CLIENT = env.getPyBulletClient()

    # --- Video setup (minimal) --------------------------------------
    # If video_size is given => use offscreen writer at exact size (works with gui=False too)
    # Else if gui and video_path => use built-in MP4 logger (GUI-sized)
    log_id = None
    writer = None
    W = H = None
    # precomputed camera + stride (for speed)
    view = proj = None
    capture_interval = 1
    renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER  # Tiny is usually faster headless

    if video_path:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        if video_size:
            W, H = int(video_size[0]), int(video_size[1])
            try:
                writer = iio.get_writer(
                    video_path,
                    fps=video_fps,
                    format="FFMPEG",
                    codec="libx264",
                    pixelformat="yuv420p",
                    ffmpeg_params=["-preset", "veryfast", "-crf", "23"],  # faster encode
                )
                print(f"[video-offscreen] Recording {W}x{H}@{video_fps} to: {video_path}")
                # precompute camera matrices once
                view = p.computeViewMatrixFromYawPitchRoll(
                    cameraTargetPosition=[0, 0, 0.75],
                    distance=1.125, yaw=45, pitch=-30, roll=0, upAxisIndex=2
                )
                aspect = W / H
                proj = p.computeProjectionMatrixFOV(fov=60, aspect=aspect, nearVal=0.01, farVal=10.0)
                # capture at most video_fps frames per second
                capture_interval = max(1, int(env.CTRL_FREQ / max(1, video_fps)))
            except Exception as e:
                print(f"[video-offscreen] Failed to start writer: {e}")
        elif gui:
            try:
                log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, video_path)
                print(f"[video] Recording to: {video_path}")
            except Exception as e:
                print(f"[video] Failed to start recording: {e}")
    # ----------------------------------------------------------------

    # ---- Helper: draw a line that appears in offscreen render ----
    # Uses thin cylinders in headless/offscreen mode; falls back to addUserDebugLine in GUI.
    created_line_bodies = []  # keep for optional cleanup (we leave them; minimal changes)
    def _draw_line(p0, p1, color=(1, 0, 0), width=1.0):
        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)
        if writer is not None or not gui:
            # geometry line (thin cylinder)
            v = p1 - p0
            L = float(np.linalg.norm(v))
            if L <= 1e-9:
                return
            center = (p0 + p1) / 2.0

            # align cylinder's local +Z to v
            z = np.array([0.0, 0.0, 1.0])
            u = v / L
            c = float(np.clip(np.dot(z, u), -1.0, 1.0))
            if c > 0.999999:
                quat = [0, 0, 0, 1]
            elif c < -0.999999:
                # 180 deg about X (or any axis orthogonal to z)
                quat = p.getQuaternionFromEuler([np.pi, 0.0, 0.0])
            else:
                axis = np.cross(z, u)
                axis_norm = np.linalg.norm(axis)
                if axis_norm < 1e-9:
                    quat = [0, 0, 0, 1]
                else:
                    axis = axis / axis_norm
                    angle = np.arccos(c)
                    quat = [axis[0]*np.sin(angle/2), axis[1]*np.sin(angle/2), axis[2]*np.sin(angle/2), np.cos(angle/2)]

            radius = max(1e-4, 0.003 * float(width))  # thin tube; tune factor if you want thicker lines
            vis = p.createVisualShape(
                shapeType=p.GEOM_CYLINDER,
                rgbaColor=[float(color[0]), float(color[1]), float(color[2]), 1.0],
                radius=radius,
                length=L,
            )
            bid = p.createMultiBody(
                baseMass=0.0,
                baseVisualShapeIndex=vis,
                basePosition=center.tolist(),
                baseOrientation=quat
            )
            created_line_bodies.append(bid)
        else:
            p.addUserDebugLine(
                lineFromXYZ=p0.tolist(),
                lineToXYZ=p1.tolist(),
                lineColorRGB=[float(color[0]), float(color[1]), float(color[2])],
                lineWidth=float(width),
                lifeTime=100,
                physicsClientId=PYB_CLIENT
            )
    # ----------------------------------------------------------------

    # Obtain drone id
    drone_ids = getattr(env, 'DRONE_IDS', None) or getattr(env, '_drone_ids', None)
    if drone_ids is None:
        raise AttributeError("Drone ID list not found—inspect env.__dict__")

    #### Initialize the logger #################################
    if logging:
        logger = Logger(logging_freq_hz=control_freq_hz,
                        num_drones=num_drones,
                        output_folder=output_folder,
                        colab=colab
                        )

    #### Initialize the controller ############################
    if drone in [DroneModel.CF2X, DroneModel.CF2P]:
        ctrl = [DSLPIDControl(drone_model=drone) for i in range(num_drones)]
        position_ctrl = [DronePositionController(drone_model=drone) for i in range(num_drones)]
        attitude_ctrl = [DroneAttitudeController(drone_model=drone) for i in range(num_drones)]

    #### Run the simulation ####################################
    action = np.zeros((num_drones, 4))
    START = time.time()
    true_obs, reward, terminated, truncated, info = env.step(action)
    old_true_obs = deepcopy(true_obs)
    obs = deepcopy(true_obs)

    references = [[], [], []]
    measurements = [[], [], []]
    condition_values = []
    smin = []
    comp_time = []
    start_measurement = False

    for i in range(0, int(duration_sec * env.CTRL_FREQ)):

        for j in range(num_drones):
            if i % (control_freq_hz / plan_freq_hz) == 0:
                #### Compute control for the current way point #############
                target_rpy = np.zeros((num_drones, 3))
                target_thrust = np.zeros((num_drones,))

                if len(initial_inputs[0]) < initialization_horizon:
                    target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(
                        control_timestep=env.CTRL_TIMESTEP,
                        cur_pos=obs[j][0:3],
                        cur_quat=obs[j][3:7],
                        cur_vel=obs[j][10:13],
                        target_pos=waypoints[wp_counter],
                        target_rpy=initial_orientation[0]
                    )
                else:
                    start_measurement = True
                    match planner_type:
                        case "dpc":
                            start_time = time.time()
                            roll, pitch, yaw, thrust, pred_x, pred_y, pred_z, diagnostics = planner.plan(obs[j], initial_inputs,
                                                                                            initial_outputs)
                            comp_time.append(time.time() - start_time)
                            target_rpy[j] = [roll[0], pitch[0], yaw[0]]
                            target_thrust[j] = thrust[0]
                            if plot_pred:
                                for t in range(1):
                                    _draw_line([pred_x[t], pred_y[t], pred_z[t]],
                                               [pred_x[t+1], pred_y[t+1], pred_z[t+1]],
                                               color=(0, 0, 1), width=2)
                            references[0].append(planner.ref_path[0, 0])
                            references[1].append(planner.ref_path[1, 0])
                            references[2].append(planner.ref_path[2, 0])
                            condition_values.append(diagnostics["condition_number"])
                            smin.append(diagnostics["min_singular_value"])

                        case "pid":
                            target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(
                                control_timestep=env.CTRL_TIMESTEP,
                                cur_pos=obs[j][0:3],
                                cur_quat=obs[j][3:7],
                                cur_vel=obs[j][10:13],
                                target_pos=waypoints[wp_counter],
                                target_rpy=initial_orientation
                            )

            action[j, :] = attitude_ctrl[j].computeRPM(control_timestep=env.CTRL_TIMESTEP,
                                                       cur_quat=obs[j][3:7],
                                                       thrust=target_thrust[j],
                                                       target_rpy=target_rpy[j],
                                                       )

        #### Step the simulation ###################################
        true_obs, reward, terminated, truncated, info = env.step(action)
        obs = deepcopy(true_obs)

        # --- Offscreen frame capture (only when writer is configured) ---
        if writer is not None and W is not None and H is not None and (i % capture_interval == 0):
            try:
                _, _, rgba, _, _ = p.getCameraImage(W, H, view, proj, renderer=renderer)
            except Exception:
                _, _, rgba, _, _ = p.getCameraImage(W, H, view, proj)
            frame = np.asarray(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
            writer.append_data(frame)
        # -------------------------------------------------------------

        if sensor_noise:
            for j in range(num_drones):
                obs[j][0:3] += rng.normal(0, position_noise_std, 3)
                current_euler = p.getEulerFromQuaternion(true_obs[j][3:7])
                noisy_euler = current_euler + rng.normal(0, orientation_noise_std, 3)
                obs[j][3:7] = p.getQuaternionFromEuler(noisy_euler)
                obs[j][10:13] += rng.normal(0, velocity_noise_std, 3)

        if wind_noise:
            for j in range(num_drones):
                drone_uid = drone_ids[j]  # pick your drone index
                Fx = rng.normal(0, wind_noise_std)
                Fy = rng.normal(0, wind_noise_std)
                p.applyExternalForce(
                    objectUniqueId=drone_uid,
                    linkIndex=-1,
                    forceObj=[Fx, Fy, 0.0],
                    posObj=[0, 0, 0],
                    flags=p.LINK_FRAME,
                    physicsClientId=PYB_CLIENT
                )

        # Append last input and output to initial inputs and outputs
        if i % (control_freq_hz / plan_freq_hz) == 0:
            if control_affine:
                # If we use the incremental input trick to make system control affine, append inputs to outputs and
                # calculate delta of the inputs as our new inputs
                initial_outputs[0].append(obs[j][0])
                initial_outputs[1].append(obs[j][1])
                initial_outputs[2].append(obs[j][2])
                # add absolute inputs as extended outputs
                initial_outputs[3].append(target_rpy[j][0])
                initial_outputs[4].append(target_rpy[j][1])
                initial_outputs[5].append(target_rpy[j][2])
                initial_outputs[6].append(target_thrust[j])
                last_two_inputs[0].append(target_rpy[j][0])
                last_two_inputs[1].append(target_rpy[j][1])
                last_two_inputs[2].append(target_rpy[j][2])
                last_two_inputs[3].append(target_thrust[j])
                if len(last_two_inputs[0]) >= 2:
                    initial_inputs[0].append(last_two_inputs[0][-1] - last_two_inputs[0][-2])
                    initial_inputs[1].append(last_two_inputs[1][-1] - last_two_inputs[1][-2])
                    initial_inputs[2].append(last_two_inputs[2][-1] - last_two_inputs[2][-2])
                    initial_inputs[3].append(last_two_inputs[3][-1] - last_two_inputs[3][-2])
            else:
                initial_inputs[0].append(target_rpy[j][0])
                initial_inputs[1].append(target_rpy[j][1])
                initial_inputs[2].append(target_rpy[j][2])
                initial_inputs[3].append(target_thrust[j])
                initial_outputs[0].append(obs[j][0])
                initial_outputs[1].append(obs[j][1])
                initial_outputs[2].append(obs[j][2])

            if start_measurement:
                measurements[0].append(true_obs[j][0])
                measurements[1].append(true_obs[j][1])
                measurements[2].append(true_obs[j][2])

            #### Go to the next way point and loop #####################
            wp_counter = wp_counter + 1 if wp_counter < (len(waypoints) - 1) else 0

            # Plot reference (red) and measured path (green) using wrapper
            if plot_ref and planner.ref_path is not None:
                ref_traj = planner.ref_path  # shape (7, T)
                for t in range(2):  # your original 2 segments
                    _draw_line(ref_traj[0:3, t], ref_traj[0:3, t + 1], color=(216/255, 27/255, 96/255), width=1)

            _draw_line(old_true_obs[j, 0:3], true_obs[j, 0:3], color=(30/255, 136/255, 229/255), width=1)
            old_true_obs = deepcopy(true_obs)

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

        if planner.total_loops > 0:
            # print("Reached goal!")
            break

    #### Stop video logging (minimal addition) ####################
    if log_id is not None:
        try:
            p.stopStateLogging(log_id)
            print("[video] Recording stopped.")
        except Exception as e:
            print(f"[video] Failed to stop recording: {e}")

    if writer is not None:
        try:
            writer.close()
            print("[video-offscreen] Recording stopped.")
        except Exception as e:
            print(f"[video-offscreen] Failed to close writer: {e}")

    #### Close the environment #################################
    env.close()

    ref = np.array(references).T
    meas = np.array(measurements).T
    err = meas - ref
    err = np.linalg.norm(err, axis=1)

    return err, comp_time, condition_values, smin, planner.config.NUM_TRAJ


if __name__ == "__main__":
    run()