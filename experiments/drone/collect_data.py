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
    NUM_WP = control_freq_hz*PERIOD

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

    for i in range(0, int(duration_sec*env.CTRL_FREQ)):

        #### Make it rain rubber ducks #############################
        # if i/env.SIM_FREQ>5 and i%10==0 and i/env.SIM_FREQ<10: p.loadURDF("duck_vhacd.urdf", [0+random.gauss(0, 0.3),-0.5+random.gauss(0, 0.3),3], p.getQuaternionFromEuler([random.randint(0,360),random.randint(0,360),random.randint(0,360)]), physicsClientId=PYB_CLIENT)


        for j in range(num_drones):
            #'''

            if i%(DEFAULT_CONTROL_FREQ_HZ/DEFAULT_PLANNER_FREQ_HZ) == 0:
                #### Compute control for the current way point #############
                target_rpy = np.zeros((num_drones, 3))
                target_thrust = np.zeros((num_drones,))
                target_pos = np.empty(3)
                target_pos[:2] = np.random.uniform(-0.1, 0.1, size=2)
                target_pos[2] = np.random.uniform(0.5, 0.7)
                target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(control_timestep=env.CTRL_TIMESTEP,
                                                                        cur_pos=obs[j][0:3],
                                                                        cur_quat=obs[j][3:7],
                                                                        cur_vel=obs[j][10:13],
                                                                        target_pos=TARGET_POS[j][wp_counters[j], :],
                                                                        #target_pos=target_pos,
                                                                        target_rpy=INIT_RPYS[j, :]
                                                                        )
                target_rpy += np.random.normal(0, 0.05, size=(3,))
                target_thrust += np.random.normal(0, 10000, size=(1,))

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