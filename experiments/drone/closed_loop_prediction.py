import argparse
import os
import time
from collections import deque

import numpy as np
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync, str2bool
from matplotlib import pyplot as plt

from controllers.data_processing import read_data
from controllers.drone.configs import drone_dpc_config
from controllers.drone.drone_dpc import DroneDPC
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController

DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1
DEFAULT_PHYSICS = Physics("pyb")
DEFAULT_GUI = True
DEFAULT_RECORD_VISION = False
DEFAULT_PLOT = True
DEFAULT_USER_DEBUG_GUI = False
DEFAULT_OBSTACLES = False
DEFAULT_SIMULATION_FREQ_HZ = 250
DEFAULT_CONTROL_FREQ_HZ = 250
DEFAULT_PLANNER_FREQ_HZ = 25
DEFAULT_DURATION_SEC = 5
DEFAULT_OUTPUT_FOLDER = 'results/drone'
DEFAULT_COLAB = False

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
        colab=DEFAULT_COLAB
        ):
    #### Initialize the simulation #############################
    H = .6
    H_STEP = .05
    R = .3
    INIT_XYZS = np.array([[R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP] for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0,  i * (np.pi/2)/num_drones] for i in range(num_drones)])

    #### Initialize a circular trajectory ######################
    PERIOD = 10
    NUM_WP = control_freq_hz * PERIOD
    # Create a list of per-drone waypoint trajectories
    TARGET_POS = []

    for j in range(num_drones):
        drone_target_pos = np.zeros((NUM_WP, 3))
        for i in range(NUM_WP):
            angle = (i / NUM_WP) * 2 * np.pi + np.pi / 2
            #drone_target_pos[i, 0] = R * np.cos(angle) + INIT_XYZS[j, 0]  # X
            #drone_target_pos[i, 1] = R * np.sin(angle) - R + INIT_XYZS[j, 1]  # Y
            drone_target_pos[i, 0] = 0
            drone_target_pos[i, 1] = 0
            drone_target_pos[i, 2] = INIT_XYZS[j, 2]  # Z (fixed per drone)

        TARGET_POS.append(drone_target_pos)

    wp_counters = np.array([int((i * NUM_WP / 6) % NUM_WP) for i in range(num_drones)])

    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                         if f.startswith('inputs_outputs') and f.endswith('.csv')]
    #data = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')
    data = read_data(f'data/drone/inputs_outputs19.csv')
    data = data[:,2:]

    config = drone_dpc_config()
    planner = DroneDPC(TARGET_POS[0], data, config)

    initial_inputs = []
    initial_outputs = []
    for i in range(config.NUM_INPUTS):
        initial_inputs.append(deque(maxlen=config.INITIALIZATION_HORIZON))
    for i in range(config.NUM_OUTPUTS):
        initial_outputs.append(deque(maxlen=config.INITIALIZATION_HORIZON))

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

    #### Initialize the controllers ############################
    if drone in [DroneModel.CF2X, DroneModel.CF2P]:
        ctrl = [DSLPIDControl(drone_model=drone) for i in range(num_drones)]
        position_ctrl = [DronePositionController(drone_model=drone) for i in range(num_drones)]
        attitude_ctrl = [DroneAttitudeController(drone_model=drone) for i in range(num_drones)]

    #### Run the simulation ####################################
    action = np.zeros((num_drones, 4))
    START = time.time()
    obs, reward, terminated, truncated, info = env.step(action)

    counter = config.PREDICTION_HORIZON
    pred_x, pred_y, pred_z = None, None, None
    predicted_outputs = [[],[],[]]
    measured_outputs = [[],[],[]]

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
                elif counter < config.PREDICTION_HORIZON-1:
                    counter += 1
                    target_rpy[j] = [roll[counter], pitch[counter], yaw[counter]]
                    target_thrust[j] = thrust[counter]
                else:
                    roll, pitch, yaw, thrust, pred_x, pred_y, pred_z = planner.plan([], initial_inputs, initial_outputs)
                    target_rpy[j] = [roll[0], pitch[0], yaw[0]]
                    target_thrust[j] = thrust[0]
                    counter = 0
                if pred_x is not None:
                    predicted_outputs[0].append(pred_x[counter])
                    predicted_outputs[1].append(pred_y[counter])
                    predicted_outputs[2].append(pred_z[counter])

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
        obs, reward, terminated, truncated, info = env.step(action)

        if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
            initial_inputs[0].append(target_rpy[j][0])
            initial_inputs[1].append(target_rpy[j][1])
            initial_inputs[2].append(target_rpy[j][2])
            initial_inputs[3].append(target_thrust[j])
            initial_outputs[0].append(obs[j][0])
            initial_outputs[1].append(obs[j][1])
            initial_outputs[2].append(obs[j][2])
            if pred_x is not None:
                measured_outputs[0].append(obs[0][0])
                measured_outputs[1].append(obs[0][1])
                measured_outputs[2].append(obs[0][2])

        #### Go to the next way point and loop #####################
        for j in range(num_drones):
            wp_counters[j] = wp_counters[j] + 1 if wp_counters[j] < (NUM_WP - 1) else 0

        #### Log the simulation ####################################
        """
        for j in range(num_drones):
            logger.log(drone=j,
                       timestamp=i / env.CTRL_FREQ,
                       state=obs[j],
                       control=np.hstack(
                           [TARGET_POS[j][wp_counters[j], 0:2], INIT_XYZS[j, 2], INIT_RPYS[j, :], np.zeros(6)])
                       # control=np.hstack([INIT_XYZS[j, :]+TARGET_POS[wp_counters[j], :], INIT_RPYS[j, :], np.zeros(6)])
                       )
        """

        #### Printout ##############################################
        #env.render()

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

    #### Close the environment #################################
    env.close()

    #print(f"Predicted outputs: {len(predicted_outputs[0])}")
    #print(f"Measured outputs: {len(measured_outputs[0])}")

    #### Save the simulation results ###########################
    # logger.save()
    #logger.save_as_csv("dpc") # Optional CSV save

    #### Plot the simulation results ###########################
    if plot:
        #logger.plot()
        plot_trajectory_comparison(predicted_outputs, measured_outputs, self.output_folder)

def plot_trajectory_comparison(predicted_outputs, measured_outputs, output_folder=None, dpi=300,):
    """
    Compare predicted vs measured trajectories

    Args:
        predicted_outputs: [[pred_x], [pred_y], [pred_z]] - list of lists
        measured_outputs: [[meas_x], [meas_y], [meas_z]] - list of lists
    """

    # Extract data
    pred_x, pred_y, pred_z = predicted_outputs[0], predicted_outputs[1], predicted_outputs[2]
    meas_x, meas_y, meas_z = measured_outputs[0], measured_outputs[1], measured_outputs[2]

    # Ensure same length for comparison
    min_len = min(len(pred_x), len(meas_x))
    pred_x, pred_y, pred_z = pred_x[:min_len], pred_y[:min_len], pred_z[:min_len]
    meas_x, meas_y, meas_z = meas_x[:min_len], meas_y[:min_len], meas_z[:min_len]

    # Calculate errors
    error_x = np.array(pred_x) - np.array(meas_x)
    error_y = np.array(pred_y) - np.array(meas_y)
    error_z = np.array(pred_z) - np.array(meas_z)
    position_error = np.sqrt(error_x ** 2 + error_y ** 2 + error_z ** 2)

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))

    # 3D trajectory plot
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(pred_x, pred_y, pred_z, 'b--', linewidth=2, label='Predicted', marker='o', markersize=3)
    ax1.plot(meas_x, meas_y, meas_z, 'r-', linewidth=2, label='Measured', marker='s', markersize=3)
    ax1.set_xlabel('X Position')
    ax1.set_ylabel('Y Position')
    ax1.set_zlabel('Z Position')
    ax1.set_title('3D Trajectory Comparison')
    ax1.legend()
    ax1.grid(True)

    # XY trajectory plot
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(pred_x, pred_y, 'b--', linewidth=2, label='Predicted', marker='o', markersize=4)
    ax2.plot(meas_x, meas_y, 'r-', linewidth=2, label='Measured', marker='s', markersize=4)
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position')
    ax2.set_title('XY Trajectory Comparison')
    ax2.legend()
    ax2.grid(True)
    ax2.axis('equal')

    # Position error over time
    ax3 = fig.add_subplot(2, 3, 3)
    time_steps = range(len(position_error))
    ax3.plot(time_steps, position_error, 'g-', linewidth=2, marker='d', markersize=4)
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Position Error')
    ax3.set_title('Position Error Over Time')
    ax3.grid(True)

    # Individual axis comparisons
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(time_steps, pred_x, 'b--', linewidth=2, label='Predicted X', marker='o', markersize=3)
    ax4.plot(time_steps, meas_x, 'r-', linewidth=2, label='Measured X', marker='s', markersize=3)
    ax4.set_xlabel('Time Step')
    ax4.set_ylabel('X Position')
    ax4.set_title('X Position Comparison')
    ax4.legend()
    ax4.grid(True)

    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(time_steps, pred_y, 'b--', linewidth=2, label='Predicted Y', marker='o', markersize=3)
    ax5.plot(time_steps, meas_y, 'r-', linewidth=2, label='Measured Y', marker='s', markersize=3)
    ax5.set_xlabel('Time Step')
    ax5.set_ylabel('Y Position')
    ax5.set_title('Y Position Comparison')
    ax5.legend()
    ax5.grid(True)

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(time_steps, pred_z, 'b--', linewidth=2, label='Predicted Z', marker='o', markersize=3)
    ax6.plot(time_steps, meas_z, 'r-', linewidth=2, label='Measured Z', marker='s', markersize=3)
    ax6.set_xlabel('Time Step')
    ax6.set_ylabel('Z Position')
    ax6.set_title('Z Position Comparison')
    ax6.legend()
    ax6.grid(True)

    plt.tight_layout()

    # Print statistics
    #todo write these to an json file
    print("Trajectory Comparison Statistics:")
    print(f"Mean position error: {np.mean(position_error):.4f}")
    print(f"Max position error: {np.max(position_error):.4f}")
    print(f"Final position error: {position_error[-1]:.4f}")
    print(f"Mean X error: {np.mean(np.abs(error_x)):.4f}")
    print(f"Mean Y error: {np.mean(np.abs(error_y)):.4f}")
    print(f"Mean Z error: {np.mean(np.abs(error_z)):.4f}")

    if True: #todo create proper variable for this
        plt.savefig(os.path.join(output_folder, '3D Trajectory Comparison.png'), dpi=dpi)
    else:
        plt.show()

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