"""Script demonstrating the joint use of simulation and control.

The simulation is run by a `CtrlAviary` environment.
The control is given by the PID implementation in `DSLPIDControl`.

Example
-------
In a terminal, run as:

    $ python pid.py

Notes
-----
The drones move, at different altitudes, along cicular trajectories
in the X-Y plane, around point (0, -.3).

"""
import os
import time
import argparse
from copy import deepcopy
from datetime import datetime
import pdb
import math
import random
import numpy as np
import pybullet as p
import matplotlib.pyplot as plt
from pathlib import Path

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync, str2bool

from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController

DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1
DEFAULT_PHYSICS = Physics("pyb_gnd_drag_dw")
DEFAULT_GUI = False
DEFAULT_RECORD_VISION = False
DEFAULT_PLOT = True
DEFAULT_USER_DEBUG_GUI = False
DEFAULT_OBSTACLES = False
DEFAULT_SIMULATION_FREQ_HZ = 250
DEFAULT_CONTROL_FREQ_HZ = 250
DEFAULT_PLANNER_FREQ_HZ = 25
DEFAULT_DURATION_SEC = 300
DEFAULT_OUTPUT_FOLDER = 'data/drone'
DEFAULT_COLAB = False

NOISE = False
WIND = True

position_noise = 0.0005
orientation_noise = 0.002
velocity_noise = 0.005

wind_std = 0.01

def run(
        drone=DEFAULT_DRONES,
        num_drones=DEFAULT_NUM_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=DEFAULT_GUI,
        record_video=DEFAULT_RECORD_VISION,
        plot=DEFAULT_PLOT,
        user_debug_gui=DEFAULT_USER_DEBUG_GUI,
        obstacles=DEFAULT_OBSTACLES,
        simulation_freq_hz=DEFAULT_SIMULATION_FREQ_HZ,
        control_freq_hz=DEFAULT_CONTROL_FREQ_HZ,
        duration_sec=DEFAULT_DURATION_SEC,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        colab=DEFAULT_COLAB
        ):
    # Paths
    script_dir = Path(__file__).resolve().parent.parent
    repo_root = script_dir.parent
    data_dir = repo_root / "data/drone"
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

    #### Initialize the simulation #############################
    H = .6
    H_STEP = .05
    R = 0.3
    INIT_XYZS = np.array([[R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP] for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0,  0] for i in range(num_drones)])

    #### Initialize a circular trajectory ######################
    PERIOD = 10
    NUM_WP = control_freq_hz*duration_sec

    TARGET_POS = []

    for j in range(num_drones):
        drone_target_pos = np.zeros((NUM_WP, 3))
        for i in range(NUM_WP):
            angle = (i / NUM_WP) * 2 * np.pi + np.pi / 2
            drone_target_pos[i, 0] = R * np.cos(angle) + INIT_XYZS[j, 0]  # X
            drone_target_pos[i, 1] = R * np.sin(angle) - R + INIT_XYZS[j, 1]  # Y
            drone_target_pos[i, 2] = INIT_XYZS[j, 2] + angle * 0.05 * np.sin(angle*2+(4*np.pi*i/NUM_WP))  # Y  # Z (fixed per drone)
            #drone_target_pos[i, 0] = 0
            #drone_target_pos[i, 1] = 0
            #drone_target_pos[i, 2] = 1


        # Optionally: add PRBS noise per drone
        #drone_target_pos[:, 0] += generate_prbs(NUM_WP, switch_interval=25, amplitude=0.1)
        #drone_target_pos[:, 1] += generate_prbs(NUM_WP, switch_interval=25, amplitude=0.1)
        #drone_target_pos[:, 2] += generate_prbs(NUM_WP, switch_interval=25, amplitude=0.1)
        # Z PRBS is not added because Z is fixed to INIT_XYZS[j, 2]

        TARGET_POS.append(drone_target_pos)

    #ref_pos = random_sine_superposition_path(duration_sec, control_freq_hz, seed=1234)
    ref_pos = random_spherical_path(300, control_freq_hz, seed=1234)
    #ref_pos = ou_velocity_path(300, 1/control_freq_hz, center=(0,0,0.6), bounds=((-0.8,0.8),(-0.8,0.8),(0.3,1.0)), seed=1234)
    wp_counters = np.array([int((i*NUM_WP/6)%NUM_WP) for i in range(num_drones)])
    wp_counters = np.array([int((i*NUM_WP/6)%NUM_WP) for i in range(num_drones)])

    #### Debug trajectory ######################################
    #### Uncomment alt. target_pos in .computeControlFromState()
    # INIT_XYZS = np.array([[.3 * i, 0, .1] for i in range(num_drones)])
    # INIT_RPYS = np.array([[0, 0,  i * (np.pi/3)/num_drones] for i in range(num_drones)])
    # NUM_WP = control_freq_hz*15
    # TARGET_POS = np.zeros((NUM_WP,3))
    # for i in range(NUM_WP):
    #     if i < NUM_WP/6:
    #         TARGET_POS[i, :] = (i*6)/NUM_WP, 0, 0.5*(i*6)/NUM_WP
    #     elif i < 2 * NUM_WP/6:
    #         TARGET_POS[i, :] = 1 - ((i-NUM_WP/6)*6)/NUM_WP, 0, 0.5 - 0.5*((i-NUM_WP/6)*6)/NUM_WP
    #     elif i < 3 * NUM_WP/6:
    #         TARGET_POS[i, :] = 0, ((i-2*NUM_WP/6)*6)/NUM_WP, 0.5*((i-2*NUM_WP/6)*6)/NUM_WP
    #     elif i < 4 * NUM_WP/6:
    #         TARGET_POS[i, :] = 0, 1 - ((i-3*NUM_WP/6)*6)/NUM_WP, 0.5 - 0.5*((i-3*NUM_WP/6)*6)/NUM_WP
    #     elif i < 5 * NUM_WP/6:
    #         TARGET_POS[i, :] = ((i-4*NUM_WP/6)*6)/NUM_WP, ((i-4*NUM_WP/6)*6)/NUM_WP, 0.5*((i-4*NUM_WP/6)*6)/NUM_WP
    #     elif i < 6 * NUM_WP/6:
    #         TARGET_POS[i, :] = 1 - ((i-5*NUM_WP/6)*6)/NUM_WP, 1 - ((i-5*NUM_WP/6)*6)/NUM_WP, 0.5 - 0.5*((i-5*NUM_WP/6)*6)/NUM_WP
    # wp_counters = np.array([0 for i in range(num_drones)])

    #### Create the environment ################################
    env = CtrlAviary(drone_model=drone,
                        num_drones=num_drones,
                        initial_xyzs=INIT_XYZS,
                        initial_rpys=INIT_RPYS,
                        physics=physics,
                        neighbourhood_radius=10,
                        pyb_freq=simulation_freq_hz,
                        ctrl_freq=control_freq_hz,
                        gui=gui,
                        record=record_video,
                        obstacles=obstacles,
                        user_debug_gui=user_debug_gui
                        )

    #### Obtain the PyBullet Client ID from the environment ####
    PYB_CLIENT = env.getPyBulletClient()

    #### Initialize the logger #################################
    logger = Logger(logging_freq_hz=control_freq_hz,
                    num_drones=num_drones,
                    output_folder=output_folder,
                    colab=colab
                    )

    drone_ids = getattr(env, 'DRONE_IDS', None) or getattr(env, '_drone_ids', None)
    if drone_ids is None:
        raise AttributeError("Drone ID list not found—inspect env.__dict__")

    #### Initialize the controllers ############################
    if drone in [DroneModel.CF2X, DroneModel.CF2P]:
        ctrl = [DSLPIDControl(drone_model=drone) for i in range(num_drones)]
        position_ctrl = [DronePositionController(drone_model=drone) for i in range(num_drones)]
        attitude_ctrl = [DroneAttitudeController(drone_model=drone) for i in range(num_drones)]

    #### Run the simulation ####################################
    action = np.zeros((num_drones,4))
    START = time.time()
    obs, reward, terminated, truncated, info = env.step(action)

    inputs = []
    outputs = []

    target_pos = np.empty(3)
    target_pos[:2] = np.random.uniform(-0.1, 0.1, size=2)
    target_pos[2] = np.random.uniform(0.5, 0.7)
    for i in range(0, int(duration_sec*env.CTRL_FREQ)):


        #### Make it rain rubber ducks #############################
        # if i/env.SIM_FREQ>5 and i%10==0 and i/env.SIM_FREQ<10: p.loadURDF("duck_vhacd.urdf", [0+random.gauss(0, 0.3),-0.5+random.gauss(0, 0.3),3], p.getQuaternionFromEuler([random.randint(0,360),random.randint(0,360),random.randint(0,360)]), physicsClientId=PYB_CLIENT)
        if i % 300 == 0:
            target_pos[:2] = np.random.uniform(-0.5, 0.5, size=2)
            #target_pos[2] = np.random.uniform(0.35, 0.85)
            target_pos[2] = 0.6

        for j in range(num_drones):
            #'''


            if i%(DEFAULT_CONTROL_FREQ_HZ/DEFAULT_PLANNER_FREQ_HZ) == 0:
                target_rpy = np.zeros((num_drones, 3))
                target_thrust = np.zeros((num_drones,))
                #### Compute control for the current way point #############
                target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(control_timestep=env.CTRL_TIMESTEP,
                                                                        cur_pos=obs[j][0:3],
                                                                        cur_quat=obs[j][3:7],
                                                                        cur_vel=obs[j][10:13],
                                                                        #target_pos=TARGET_POS[j][wp_counters[j], :],
                                                                        target_pos=ref_pos[wp_counters[j], :],
                                                                        #target_pos=target_pos,
                                                                        target_rpy=INIT_RPYS[j, :]
                                                                        )
                #target_rpy += np.random.normal(0, 0.05, size=(3,))
                #target_thrust += np.random.normal(0, 10000, size=(1,))

            action[j, :] = attitude_ctrl[j].computeRPM(control_timestep=env.CTRL_TIMESTEP,
                                                                    cur_quat=obs[j][3:7],
                                                                    thrust=target_thrust[j],
                                                                    target_rpy=target_rpy[j],
                                                                    )
            #'''
            '''
            action[j,:], _, _ = ctrl[j].computeControlFromState(control_timestep=env.CTRL_TIMESTEP,
                                                                state=obs[j],
                                                                target_pos=np.hstack([TARGET_POS[wp_counters[j], 0:2], INIT_XYZS[j, 2]]),
            )
            '''

        #### Step the simulation ###################################
        true_obs, reward, terminated, truncated, info = env.step(action)

        obs = deepcopy(true_obs)

        if NOISE:
            for j in range(num_drones):
                obs[j][0:3] += np.random.normal(0, position_noise, 3)
                current_euler = p.getEulerFromQuaternion(true_obs[j][3:7])
                noisy_euler = current_euler + np.random.normal(0, orientation_noise, 3)
                obs[j][3:7] = p.getQuaternionFromEuler(noisy_euler)
                obs[j][10:13] += np.random.normal(0, velocity_noise, 3)
        if WIND:
            for j in range(num_drones):
                drone_uid = drone_ids[j]  # pick your drone index
                Fx = np.random.normal(0, wind_std)
                Fy = np.random.normal(0, wind_std)
                p.applyExternalForce(
                    objectUniqueId=drone_uid,
                    linkIndex=-1,
                    forceObj=[Fx, Fy, 0.0],
                    posObj=[0, 0, 0],
                    flags=p.LINK_FRAME,
                    physicsClientId=PYB_CLIENT
                )


        if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
            inputs.append(list(target_rpy[0]) + [target_thrust[0]])
            outputs.append(obs[0][0:3])
            # outputs.append(np.concatenate((obs[0][0:3], p.getEulerFromQuaternion(obs[0][3:7]))))

        #### Go to the next way point and loop #####################
        for j in range(num_drones):
            wp_counters[j] = wp_counters[j] + 1 if wp_counters[j] < (NUM_WP-1) else 0

        #### Log the simulation ####################################
        for j in range(num_drones):
            logger.log(drone=j,
                       timestamp=i/env.CTRL_FREQ,
                       state=obs[j],
                       control=np.hstack([TARGET_POS[j][wp_counters[j], 0:2], INIT_XYZS[j, 2], INIT_RPYS[j, :], np.zeros(6)])
                       # control=np.hstack([INIT_XYZS[j, :]+TARGET_POS[wp_counters[j], :], INIT_RPYS[j, :], np.zeros(6)])
                       )

        #### Printout ##############################################
        env.render()

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

    #### Close the environment #################################
    env.close()

    #### Save the simulation results ###########################
    #logger.save()
    #logger.save_as_csv("pid") # Optional CSV save
    np.savetxt(save_path, np.concatenate((inputs, outputs), axis=1))

    #### Plot the simulation results ###########################
    if plot:
        logger.plot()

def ou_velocity_path(T, dt, v_max=1.0, tau=1.0, sigma=1.0,
                     center=(0,0,0.6), bounds=((-0.8,0.8),(-0.8,0.8),(0.4,1.0)),
                     seed=None):
    """
    tau: mean-reversion time (larger = smoother)
    sigma: diffusion (larger = wigglier)
    v_max: hard speed cap (m/s)
    """
    rng = np.random.default_rng(seed)
    N = int(T/dt)
    pos = np.zeros((N,3)); vel = np.zeros((N,3))
    pos[0] = np.array(center)

    for i in range(1, N):
        # OU step on velocity
        dv = (-vel[i-1]/tau)*dt + sigma*np.sqrt(dt)*rng.standard_normal(3)
        vel[i] = vel[i-1] + dv
        # Cap speed smoothly
        speed = np.linalg.norm(vel[i])
        if speed > v_max:
            vel[i] *= (v_max / (speed + 1e-9))

        # Integrate
        pos[i] = pos[i-1] + vel[i]*dt

        # Soft boundary handling: nudge back to center near edges
        for ax, (lo, hi), c in zip(range(3), bounds, center):
            if pos[i,ax] < lo: vel[i,ax] += (c - pos[i,ax]) * dt / max(1e-3, tau)
            if pos[i,ax] > hi: vel[i,ax] += (c - pos[i,ax]) * dt / max(1e-3, tau)

        # Keep z slowly drifting around center (optional)
        # vel[i,2] *= 0.5
    return pos

def random_sine_superposition_path(
    duration_sec,
    ctrl_freq,
    center=(0.0, 0.0, 0.6),

    # SIZE
    R_xy=(0.6, 0.6),            # bigger XY footprint (rx, ry). Your circle was ~ (0.3,0.3)
    R_z=0.15,                   # vertical amplitude

    # BASE TURN RATE
    base_period=8.0,            # smaller → faster turning; your circle used 10.0

    # CURVINESS & RANDOMNESS
    num_harmonics=5,            # add more low harmonics (2..num_harmonics)
    harm_gain=0.18,             # fraction of R_xy amplitude applied to harmonics
    harm_decay=2.0,             # amplitude_k ~ harm_gain / k**harm_decay (keeps it smooth)
    detune_xy_range=(0.01, 0.04), # slight wx/wy mismatch → non-closing, more variety
    rotate_xy_deg=20.0,         # rotate the whole XY path to avoid axis-alignment

    # Z MOTION
    z_period_mult=0.45,         # z frequency = z_period_mult * base frequency
    z_harmonics=2,              # small vertical harmonics
    z_slowdown=0.6,             # <1 makes z gentler than XY

    # SPEED SHAPING
    target_speed=0.7,           # m/s RMS target (keeps per-step spacing right)
    seed=None
):
    """
    Long, non-repeating, C^∞-smooth path: sums a few very low-freq sinusoids
    (like a randomized Lissajous) with controlled bandwidth and speed.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / ctrl_freq
    N  = int(duration_sec * ctrl_freq)
    t  = np.arange(N) * dt

    # base frequency and slight detunes so it won't close
    w0 = 2*np.pi / base_period
    detx = rng.uniform(*detune_xy_range) * (1 if rng.random() < 0.5 else -1)
    dety = rng.uniform(*detune_xy_range) * (1 if rng.random() < 0.5 else -1)
    wx, wy = w0*(1.0 + detx), w0*(1.0 + dety)

    # rotation matrix for XY footprint
    th = np.deg2rad(rotate_xy_deg)
    Rrot = np.array([[ np.cos(th), -np.sin(th)],
                     [ np.sin(th),  np.cos(th)]])

    # base “circle-like” components in a rotated frame
    phx = rng.uniform(0, 2*np.pi)
    phy = phx - np.pi/2 + rng.uniform(-0.25, 0.25)
    x = np.cos(wx*t + phx)
    y = np.sin(wy*t + phy)

    # add smooth low-frequency harmonics
    for k in range(2, num_harmonics+1):
        amp_kx = harm_gain / (k**harm_decay)
        amp_ky = harm_gain / (k**harm_decay)
        x += amp_kx * np.cos(k*wx*t + rng.uniform(0, 2*np.pi))
        y += amp_ky * np.sin(k*wy*t + rng.uniform(0, 2*np.pi))

    # scale/rotate XY
    xy = np.vstack([x, y]).T @ Rrot.T
    xy[:,0] *= R_xy[0]
    xy[:,1] *= R_xy[1]

    # vertical: very smooth, slightly slower
    wz = w0 * z_period_mult * (1.0 + rng.uniform(-0.05, 0.05))
    z = R_z*np.sin(wz*t + rng.uniform(0, 2*np.pi))
    for kz in range(2, z_harmonics+1):
        z += (R_z * 0.35 / (kz**2)) * np.sin(kz*wz*t + rng.uniform(0, 2*np.pi))
    z *= z_slowdown

    # assemble, centered
    x = center[0] + xy[:,0]
    y = center[1] + xy[:,1]
    z = center[2] + z

    # --- speed normalization to hit target_speed (keeps smoothness) ---
    # numerical derivatives
    vx = np.gradient(x, dt); vy = np.gradient(y, dt); vz = np.gradient(z, dt)
    v_rms = np.sqrt(np.mean(vx**2 + vy**2 + vz**2)) + 1e-12
    if target_speed is not None:
        s = target_speed / v_rms
        x = center[0] + (x - center[0]) * s
        y = center[1] + (y - center[1]) * s
        z = center[2] + (z - center[2]) * s

    return np.stack([x, y, z], axis=1)

def random_spherical_path(
    duration_sec,
    ctrl_freq,
    center=(0.0, -0.3, 0.6),   # sphere center
    radius=0.10,               # sphere radius (your R~0.3)
    surf_speed=1.5,            # m/s along the surface
    tau=1.0,                   # OU correlation time [s] (larger = smoother turns)
    sigma=0.2,                 # OU diffusion (larger = wigglier)
    z_min=0.1,                # keep path above this absolute z (optional)
    z_max=None,                # and/or below this absolute z (optional)
    seed=None
):
    """
    Returns ref_pos [N,3] on the sphere centered at `center` with radius `radius`.
    Motion is smooth and bounded; speed stays about `surf_speed`.
    If z_min/z_max are set, the path stays in a spherical *band* using a soft nudge.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0/ctrl_freq
    N  = int(duration_sec*ctrl_freq)

    # Initial direction on the sphere (unit vector)
    n = np.array([0.0, 0.0, 1.0])  # start at "north pole" relative to center
    # Smooth "angular velocity seed" in R^3 (OU state)
    w = np.zeros(3)

    # target angular speed (rad/s) for the desired surface speed
    omega = surf_speed / max(1e-9, radius)

    # Helper: project vector `a` to the tangent space at `n` (S^2)
    def tangent(a, n):
        return a - np.dot(a, n) * n

    # Preallocate
    pos = np.zeros((N, 3))
    for i in range(N):
        # OU step in R^3
        dw = (-w/tau)*dt + sigma*np.sqrt(dt)*rng.standard_normal(3)
        w  = w + dw

        # Tangential direction at current point
        tdir = tangent(w, n)
        nt   = np.linalg.norm(tdir)
        if nt < 1e-9:
            # regenerate a random tangent if degenerate
            rand = rng.standard_normal(3)
            tdir = tangent(rand, n)
            nt   = np.linalg.norm(tdir)

        # Enforce desired angular speed
        v_tan = (omega/nt) * tdir

        # Soft band constraints (optional): nudge away from forbidden z
        if z_min is not None or z_max is not None:
            # Current world position and z
            p = center + radius * n
            # Build a small corrective velocity within the tangent plane
            corr = np.zeros(3)
            if (z_min is not None) and (p[2] < z_min):
                # push "up" along the tangent component of +z
                corr += tangent(np.array([0,0,1.0]), n)
            if (z_max is not None) and (p[2] > z_max):
                # push "down" along the tangent component of -z
                corr += tangent(np.array([0,0,-1.0]), n)
            if np.linalg.norm(corr) > 1e-12:
                corr = corr / (np.linalg.norm(corr) + 1e-12)
                # blend a small fraction of correction to keep band gently
                v_tan = 0.9*v_tan + 0.1*omega*corr

        # Integrate on S^2 with a small Euler step + renormalize
        n = n + dt * v_tan
        n = n / (np.linalg.norm(n) + 1e-12)

        pos[i] = center + radius * n

    return pos

if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Helix flight script using CtrlAviary and DSLPIDControl')
    parser.add_argument('--drone',              default=DEFAULT_DRONES,     type=DroneModel,    help='Drone model (default: CF2X)', metavar='', choices=DroneModel)
    parser.add_argument('--num_drones',         default=DEFAULT_NUM_DRONES,          type=int,           help='Number of drones (default: 3)', metavar='')
    parser.add_argument('--physics',            default=DEFAULT_PHYSICS,      type=Physics,       help='Physics updates (default: PYB)', metavar='', choices=Physics)
    parser.add_argument('--gui',                default=DEFAULT_GUI,       type=str2bool,      help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VISION,      type=str2bool,      help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,       type=str2bool,      help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--user_debug_gui',     default=DEFAULT_USER_DEBUG_GUI,      type=str2bool,      help='Whether to add debug lines and parameters to the GUI (default: False)', metavar='')
    parser.add_argument('--obstacles',          default=DEFAULT_OBSTACLES,       type=str2bool,      help='Whether to add obstacles to the environment (default: True)', metavar='')
    parser.add_argument('--simulation_freq_hz', default=DEFAULT_SIMULATION_FREQ_HZ,        type=int,           help='Simulation frequency in Hz (default: 240)', metavar='')
    parser.add_argument('--control_freq_hz',    default=DEFAULT_CONTROL_FREQ_HZ,         type=int,           help='Control frequency in Hz (default: 48)', metavar='')
    parser.add_argument('--duration_sec',       default=DEFAULT_DURATION_SEC,         type=int,           help='Duration of the simulation in seconds (default: 5)', metavar='')
    parser.add_argument('--output_folder',     default=DEFAULT_OUTPUT_FOLDER, type=str,           help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB, type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))