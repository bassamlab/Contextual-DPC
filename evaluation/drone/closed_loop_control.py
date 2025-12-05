import argparse
import os
import time
from collections import deque
from copy import deepcopy

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync, str2bool

from controllers.data_processing.loading import read_data
from controllers.drone_dpc.configs import drone_dpc_config
from controllers.drone_dpc.drone_attitude_controller import DroneAttitudeController
from controllers.drone_dpc.drone_dpc import DroneDPC
from controllers.drone_dpc.drone_position_controller import DronePositionController

DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1
DEFAULT_PHYSICS = Physics("pyb_gnd_drag_dw")
DEFAULT_GUI = True
DEFAULT_RECORD_VISION = False
DEFAULT_PLOT = True
DEFAULT_USER_DEBUG_GUI = False
DEFAULT_OBSTACLES = False
DEFAULT_SIMULATION_FREQ_HZ = 250
DEFAULT_CONTROL_FREQ_HZ = 250
DEFAULT_PLANNER_FREQ_HZ = 25
DEFAULT_DURATION_SEC = 20
DEFAULT_OUTPUT_FOLDER = 'results/drone'
DEFAULT_COLAB = False
DEFAULT_LOGGING = True

CONTROLLER = "dpc"

PLOT_REF = True
NOISE = False
WIND = True

position_noise = 0.0005
orientation_noise = 0.002
velocity_noise = 0.005

wind_std = 0.01

rng = np.random.default_rng(8314)


def run(drone=DEFAULT_DRONES,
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
        colab=DEFAULT_COLAB,
        logging=DEFAULT_LOGGING,
        config=None,
        seed=None
        ):
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng(0)

    #### Initialize the simulation #############################
    H = .6
    H_STEP = .05
    R = .3
    INIT_XYZS = np.array(
        [[R * np.cos((i / 6) * 2 * np.pi + np.pi / 2), R * np.sin((i / 6) * 2 * np.pi + np.pi / 2) - R, H + i * H_STEP]
         for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0, i * (np.pi / 2) / num_drones] for i in range(num_drones)])

    #### Initialize a circular trajectory ######################
    PERIOD = 1
    NUM_WP = control_freq_hz * PERIOD
    # Create a list of per-drone waypoint trajectories
    TARGET_POS = []

    for j in range(num_drones):
        drone_target_pos = np.zeros((NUM_WP, 3))
        for i in range(NUM_WP):
            t = (i / NUM_WP) * 2 * np.pi  # time parameter
            phase_shift = 2 * np.pi * j / num_drones

            # 3D figure-8
            drone_target_pos[i, 0] = R * np.sin(t + phase_shift) + INIT_XYZS[j, 0]  # X
            drone_target_pos[i, 1] = R * np.sin(t + phase_shift) * np.cos(t + phase_shift) + INIT_XYZS[j, 1]  # Y
            drone_target_pos[i, 2] = INIT_XYZS[j, 2] + 0.2 * np.sin(2 * (t + phase_shift))  # Z wiggle
            #drone_target_pos[i, 2] = 0.6

        TARGET_POS.append(drone_target_pos)

    wp_counters = np.array([int((i * NUM_WP / 6) % NUM_WP) for i in range(num_drones)])

    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                         if f.startswith('inputs_outputs') and f.endswith('.csv')]
    data = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')

    if config is None:
        config = drone_dpc_config()
    planner = DroneDPC(TARGET_POS[0], data, config)

    initial_inputs = []
    initial_outputs = []
    last_two_inputs = []
    for i in range(config.NUM_INPUTS):
        initial_inputs.append(deque(maxlen=config.INITIALIZATION_HORIZON))
    for i in range(config.NUM_OUTPUTS):
        initial_outputs.append(deque(maxlen=config.INITIALIZATION_HORIZON))
    for i in range(config.NUM_INPUTS):
        last_two_inputs.append(deque(maxlen=2))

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
    if logging:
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
    action = np.zeros((num_drones, 4))
    START = time.time()
    obs, reward, terminated, truncated, info = env.step(action)

    references = [[], [], []]
    measurements = [[], [], []]
    start_measurement = False

    for i in range(0, int(duration_sec * env.CTRL_FREQ)):

        #### Make it rain rubber ducks #############################
        # if i/env.SIM_FREQ>5 and i%10==0 and i/env.SIM_FREQ<10: p.loadURDF("duck_vhacd.urdf", [0+random.gauss(0, 0.3),-0.5+random.gauss(0, 0.3),3], p.getQuaternionFromEuler([random.randint(0,360),random.randint(0,360),random.randint(0,360)]), physicsClientId=PYB_CLIENT)

        for j in range(num_drones):
            # '''
            if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
                #### Compute control for the current way point #############
                target_rpy = np.zeros((DEFAULT_NUM_DRONES, 3))
                target_thrust = np.zeros((DEFAULT_NUM_DRONES,))

                if len(initial_inputs[0]) < config.INITIALIZATION_HORIZON:
                    target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(
                        control_timestep=env.CTRL_TIMESTEP,
                        cur_pos=obs[j][0:3],
                        cur_quat=obs[j][3:7],
                        cur_vel=obs[j][10:13],
                        target_pos=TARGET_POS[j][wp_counters[j], :],
                        # target_pos=INIT_XYZS[j, :] + TARGET_POS[wp_counters[j], :],
                        target_rpy=INIT_RPYS[j, :]
                    )
                else:
                    start_measurement = True
                    match CONTROLLER:
                        case "dpc":
                            roll, pitch, yaw, thrust, pred_x, pred_y, pred_z = planner.plan(obs[j], initial_inputs,
                                                                                            initial_outputs)
                            target_rpy[j] = [roll[0], pitch[0], yaw[0]]
                            target_thrust[j] = thrust[0]
                            if PLOT_REF:
                                for t in range(2):#range(len(pred_x) - 1):
                                    p.addUserDebugLine(
                                        lineFromXYZ=[pred_x[t], pred_y[t], pred_z[t]],
                                        lineToXYZ=[pred_x[t + 1], pred_y[t + 1], pred_z[t + 1]],
                                        lineColorRGB=[0, 0, 1],  # blue
                                        lineWidth=2,
                                        lifeTime=100,
                                        physicsClientId=PYB_CLIENT
                                    )
                            references[0].append(planner.ref_path[0, 0])
                            references[1].append(planner.ref_path[1, 0])
                            references[2].append(planner.ref_path[2, 0])
                        case "pid":
                            target_rpy[j], target_thrust[j] = position_ctrl[j].computeRPYandThrust(
                                control_timestep=env.CTRL_TIMESTEP,
                                cur_pos=obs[j][0:3],
                                cur_quat=obs[j][3:7],
                                cur_vel=obs[j][10:13],
                                target_pos=TARGET_POS[j][wp_counters[j], :],
                                # target_pos=INIT_XYZS[j, :] + TARGET_POS[wp_counters[j], :],
                                target_rpy=INIT_RPYS[j, :]
                            )
                            references[0].append(TARGET_POS[j][planner.waypoint_counter, 0])
                            references[1].append(TARGET_POS[j][planner.waypoint_counter, 1])
                            references[2].append(TARGET_POS[j][planner.waypoint_counter, 2])

            action[j, :] = attitude_ctrl[j].computeRPM(control_timestep=env.CTRL_TIMESTEP,
                                                       cur_quat=obs[j][3:7],
                                                       thrust=target_thrust[j],
                                                       target_rpy=target_rpy[j],
                                                       )
            # '''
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
                obs[j][0:3] += rng.normal(0, position_noise, 3)
                current_euler = p.getEulerFromQuaternion(true_obs[j][3:7])
                noisy_euler = current_euler + rng.normal(0, orientation_noise, 3)
                obs[j][3:7] = p.getQuaternionFromEuler(noisy_euler)
                obs[j][10:13] += rng.normal(0, velocity_noise, 3)

        if WIND:
            for j in range(num_drones):
                drone_uid = drone_ids[j]  # pick your drone index
                Fx = rng.normal(0, wind_std)
                Fy = rng.normal(0, wind_std)
                p.applyExternalForce(
                    objectUniqueId=drone_uid,
                    linkIndex=-1,
                    forceObj=[Fx, Fy, 0.0],
                    posObj=[0, 0, 0],
                    flags=p.LINK_FRAME,
                    physicsClientId=PYB_CLIENT
                )

        if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
            if config.CONTROL_AFFINE:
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

            # initial_outputs[3].append(p.getEulerFromQuaternion(obs[j][3:7])[0])
            # initial_outputs[4].append(p.getEulerFromQuaternion(obs[j][3:7])[1])
            # initial_outputs[5].append(p.getEulerFromQuaternion(obs[j][3:7])[2])
            if start_measurement:
                measurements[0].append(true_obs[j][0])
                measurements[1].append(true_obs[j][1])
                measurements[2].append(true_obs[j][2])

            #### Go to the next way point and loop #####################
            for j in range(num_drones):
                wp_counters[j] = wp_counters[j] + 1 if wp_counters[j] < (NUM_WP - 1) else 0
                if PLOT_REF:
                    # p.addUserDebugText(
                    #     text="X",
                    #     textPosition=TARGET_POS[j][planner.waypoint_counter, :],
                    #     textColorRGB=[1, 0, 0],
                    #     textSize=1.5,
                    #     lifeTime=1,
                    #     physicsClientId=PYB_CLIENT
                    # )
                    if planner.ref_path is not None:
                        ref_traj = planner.ref_path  # shape (7, T)
                        for t in range(2):#range(ref_traj.shape[1] - 1):
                            p.addUserDebugLine(
                                lineFromXYZ=ref_traj[0:3, t].tolist(),
                                lineToXYZ=ref_traj[0:3, t + 1].tolist(),
                                lineColorRGB=[1, 0, 0],
                                lineWidth=2,
                                lifeTime=100,
                                physicsClientId=PYB_CLIENT,
                            )

        #### Log the simulation ####################################
        if i%DEFAULT_SIMULATION_FREQ_HZ == 0:
            for j in range(num_drones):
                if logging:
                    logger.log(drone=j,
                               timestamp=i / env.CTRL_FREQ,
                               state=obs[j],
                               control=np.hstack(
                                   [TARGET_POS[j][wp_counters[j], 0:2], INIT_XYZS[j, 2], INIT_RPYS[j, :], np.zeros(6)])
                               # control=np.hstack([INIT_XYZS[j, :]+TARGET_POS[wp_counters[j], :], INIT_RPYS[j, :], np.zeros(6)])
                               )

            #### Printout ##############################################
            #env.render()

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

        if planner.total_loops > 0:
            print(planner.waypoint_counter)
            print(len(planner.waypoints))
            print("Reached goal!")
            break
    #### Close the environment #################################
    env.close()

    ref = np.array(references).T
    meas = np.array(measurements).T
    err = meas - ref
    norm_e = np.linalg.norm(err, axis=1)
    rmse = np.sqrt(np.mean(norm_e**2))
    print(f"RMSE: {rmse}")

    return rmse


    #### Save the simulation results ###########################
    # logger.save()
    # logger.save_as_csv("dpc")  # Optional CSV save

    #### Plot the simulation results ###########################
    if plot:
        logger.plot()


if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Helix flight script using CtrlAviary and DSLPIDControl')
    parser.add_argument('--drone', default=DEFAULT_DRONES, type=DroneModel, help='Drone model (default: CF2X)',
                        metavar='', choices=DroneModel)
    parser.add_argument('--num_drones', default=DEFAULT_NUM_DRONES, type=int, help='Number of drones (default: 3)',
                        metavar='')
    parser.add_argument('--physics', default=DEFAULT_PHYSICS, type=Physics, help='Physics updates (default: PYB)',
                        metavar='', choices=Physics)
    parser.add_argument('--gui', default=DEFAULT_GUI, type=str2bool, help='Whether to use PyBullet GUI (default: True)',
                        metavar='')
    parser.add_argument('--record_video', default=DEFAULT_RECORD_VISION, type=str2bool,
                        help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--plot', default=DEFAULT_PLOT, type=str2bool,
                        help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--user_debug_gui', default=DEFAULT_USER_DEBUG_GUI, type=str2bool,
                        help='Whether to add debug lines and parameters to the GUI (default: False)', metavar='')
    parser.add_argument('--obstacles', default=DEFAULT_OBSTACLES, type=str2bool,
                        help='Whether to add obstacles to the environment (default: True)', metavar='')
    parser.add_argument('--simulation_freq_hz', default=DEFAULT_SIMULATION_FREQ_HZ, type=int,
                        help='Simulation frequency in Hz (default: 240)', metavar='')
    parser.add_argument('--control_freq_hz', default=DEFAULT_CONTROL_FREQ_HZ, type=int,
                        help='Control frequency in Hz (default: 48)', metavar='')
    parser.add_argument('--duration_sec', default=DEFAULT_DURATION_SEC, type=int,
                        help='Duration of the simulation in seconds (default: 5)', metavar='')
    parser.add_argument('--output_folder', default=DEFAULT_OUTPUT_FOLDER, type=str,
                        help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab', default=DEFAULT_COLAB, type=bool,
                        help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))
