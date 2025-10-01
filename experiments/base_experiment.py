import os
import time
from collections import deque
import numpy as np

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync

from controllers.data_processing import read_data
from controllers.drone.configs import drone_dpc_config
from controllers.drone.drone_dpc import DroneDPC
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController


#TODO clean up setup using hydra configuration management and data classes
class BaseDroneExperiment:
    """Base class for drone experiments."""
    def __init__(self, args):
        self.args = args
        self.env = None
        self.logger = None
        self.position_ctrl = None
        self.attitude_ctrl = None
        self.PYB_CLIENT = None
        self.INIT_XYZS = None
        self.INIT_RPYS = None
        self.TARGET_POS = None
        self.wp_counters = None
        self.NUM_WP = None
        self.data = None
        self.config = None
        self.planner = None
        self.initial_inputs = None
        self.initial_outputs = None

    def setup_environment(self):
        self.INIT_XYZS, self.INIT_RPYS = self.make_initial_positions()
        self.env = CtrlAviary(
            drone_model=self.args.drone,
            num_drones=self.args.num_drones,
            initial_xyzs=self.INIT_XYZS,
            initial_rpys=self.INIT_RPYS,
            physics=self.args.physics,
            neighbourhood_radius=10,
            pyb_freq=self.args.simulation_freq_hz,
            ctrl_freq=self.args.control_freq_hz,
            gui=self.args.gui,
            record=self.args.record_video,
            obstacles=self.args.obstacles,
            user_debug_gui=self.args.user_debug_gui
        )
        self.PYB_CLIENT = self.env.getPyBulletClient()
        self.logger = Logger(
            logging_freq_hz=self.args.control_freq_hz,
            num_drones=self.args.num_drones,
            output_folder=self.args.output_folder,
            colab=self.args.colab
        )

    def setup_controllers(self):
        drone = self.args.drone
        num_drones = self.args.num_drones
        if hasattr(self.args, "drone"):
            self.position_ctrl = [DronePositionController(drone_model=drone) for _ in range(num_drones)]
            self.attitude_ctrl = [DroneAttitudeController(drone_model=drone) for _ in range(num_drones)]
        else:
            self.position_ctrl = []
            self.attitude_ctrl = []

    def make_initial_positions(self):
        # Default: circle arrangement
        H = .6
        H_STEP = .05
        R = .3
        num_drones = self.args.num_drones
        xyzs = np.array([[R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP]
                         for i in range(num_drones)])
        rpys = np.array([[0, 0, i * (np.pi/2)/num_drones] for i in range(num_drones)])
        return xyzs, rpys

    def setup_waypoints(self):
        # To be overridden in subclass
        self.TARGET_POS = None
        self.wp_counters = None
        self.NUM_WP = None

    def setup_data_and_planner(self):
        # Loads latest data and sets up planner
        numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                             if f.startswith('inputs_outputs') and f.endswith('.csv')]
        self.data = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')
        self.config = drone_dpc_config()
        self.planner = DroneDPC(self.TARGET_POS[0], self.data, self.config)
        self.initial_inputs = [deque(maxlen=self.config.INITIALIZATION_HORIZON) for _ in range(self.config.NUM_INPUTS)]
        self.initial_outputs = [deque(maxlen=self.config.INITIALIZATION_HORIZON) for _ in range(self.config.NUM_OUTPUTS)]

    def step_control(self, i, obs, action):
        # To be overridden in subclass
        pass

    def log_step(self, i, obs):
        # Default logging
        for j in range(self.args.num_drones):
            self.logger.log(
                drone=j,
                timestamp=i / self.env.CTRL_FREQ,
                state=obs[j],
                control=np.hstack(
                    [self.TARGET_POS[j][self.wp_counters[j], 0:2], self.INIT_XYZS[j, 2], self.INIT_RPYS[j, :], np.zeros(6)])
            )

    def render_step(self):
        self.env.render()

    def sync_step(self, i, START):
        if self.args.gui:
            sync(i, START, self.env.CTRL_TIMESTEP)

    def end_experiment(self):
        self.env.close()
        self.logger.save_as_csv("dpc")
        if self.args.plot:
            self.logger.plot()

    def run(self):
        self.setup_environment()
        self.setup_controllers()
        self.setup_waypoints()
        self.setup_data_and_planner()
        action = np.zeros((self.args.num_drones, 4))
        START = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)

        for i in range(int(self.args.duration_sec * self.env.CTRL_FREQ)):
            self.step_control(i, obs, action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.log_step(i, obs)
            self.render_step()
            self.sync_step(i, START)
        self.end_experiment()