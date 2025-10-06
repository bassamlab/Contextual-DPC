import os
import time
from collections import deque
from typing import Any, Optional, Tuple, List
import numpy as np
import yaml

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync

from controllers.data_processing import read_data
from controllers.drone.configs import drone_dpc_config
from controllers.drone.drone_dpc import DroneDPC
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController

from experiments.paths import *
from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore

@dataclass
class DroneExperimentConfig:
    """
    Configuration schema for drone experiments.
    - Dataclass provides type safety and default values.
    - Hydra YAML allows run-specific overrides.
    - CLI allows instant overrides and sweeps.
    """
    drone: str = "cf2x"
    num_drones: int = 3
    path_type: str = "circular"
    path_params: dict = field(default_factory=lambda: {"radius": 1.0, "period": 2})
    physics: str = "pyb"
    simulation_freq_hz: int = 240
    control_freq_hz: int = 48
    gui: bool = True
    record_video: bool = False
    obstacles: bool = False
    user_debug_gui: bool = False
    output_folder: str = "results"
    colab: bool = False
    plot: bool = True
    duration_sec: int = 10
    initial_height: float = 0.6
    initial_height_step: float = 0.05
    initial_radius: float = 0.3

# Register the config with Hydra's ConfigStore for structured config usage.
cs = ConfigStore.instance()
cs.store(name="drone_experiment_config", node=DroneExperimentConfig)

@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DroneExperimentConfig) -> None:
    """
    Loads configuration (merging dataclass, YAML, CLI), starts experiment.
    """
    experiment = BaseDroneExperiment(cfg)
    experiment.run()

class BaseDroneExperiment:
    """
    Base class for drone experiments. Handles environment setup, controller and planner initialization,
    main experiment loop, logging, and configuration saving.
    """

    def __init__(self, cfg: DroneExperimentConfig):
        """
        Initialize experiment with config.

        Args:
            cfg (DroneExperimentConfig): Experiment configuration.
        """
        self.cfg: DroneExperimentConfig = cfg
        self.env: Optional[CtrlAviary] = None
        self.logger: Optional[Logger] = None
        self.position_ctrl: Optional[List[DronePositionController]] = None
        self.attitude_ctrl: Optional[List[DroneAttitudeController]] = None
        self.PYB_CLIENT: Optional[Any] = None
        self.path_function: PathFunction = None
        self.INIT_XYZS: Optional[np.ndarray] = None
        self.INIT_RPYS: Optional[np.ndarray] = None
        self.TARGET_POS: Optional[Any] = None
        self.wp_counters: Optional[Any] = None
        self.NUM_WP: Optional[Any] = None
        self.data: Optional[Any] = None
        self.planner: Optional[Any] = None
        self.initial_inputs: Optional[List[deque]] = None
        self.initial_outputs: Optional[List[deque]] = None

    def setup_environment(self) -> None:
        """
        Set up the simulation environment and logger.
        """
        self.INIT_XYZS, self.INIT_RPYS = self.make_initial_positions()
        #setting up control control environment
        self.env = CtrlAviary(
            drone_model=self.cfg.drone,
            num_drones=self.cfg.num_drones,
            initial_xyzs=self.INIT_XYZS,
            initial_rpys=self.INIT_RPYS,
            physics=self.cfg.physics,
            neighbourhood_radius=10,
            pyb_freq=self.cfg.simulation_freq_hz,
            ctrl_freq=self.cfg.control_freq_hz,
            gui=self.cfg.gui,
            record=self.cfg.record_video,
            obstacles=self.cfg.obstacles,
            user_debug_gui=self.cfg.user_debug_gui
        )
        self.PYB_CLIENT = self.env.getPyBulletClient()

        #setting up logger
        self.logger = Logger(
            logging_freq_hz=self.cfg.control_freq_hz,
            num_drones=self.cfg.num_drones,
            output_folder=self.cfg.output_folder,
            colab=self.cfg.colab
        )

        #setting up path
        if self.cfg.path_type == "circular":
            self.path_function = DroneCircularPath(**self.cfg.path_params)
        elif self.cfg.path_type == "stationary":
            self.path_function = DroneStationaryPath(**self.cfg.path_params)
        else:
            raise ValueError(f"Unknown path_type: {self.cfg.path_type}")

    def save_config(self) -> None:
        """
        Save the current experiment configuration to a YAML file for reproducibility.
        """
        config_path = os.path.join(self.cfg.output_folder, "experiment_config.yaml")
        os.makedirs(self.cfg.output_folder, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(self.cfg.__dict__, f)

    def setup_controllers(self) -> None:
        """
        Initialize position and attitude controllers for each drone.
        """
        drone = self.cfg.drone
        num_drones = self.cfg.num_drones
        self.position_ctrl = [DronePositionController(drone_model=drone) for _ in range(num_drones)]
        self.attitude_ctrl = [DroneAttitudeController(drone_model=drone) for _ in range(num_drones)]

    def make_initial_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate initial positions and orientations for drones in a circle by default.

        Returns:
            Tuple of xyz positions and rpy orientations (np.ndarray, np.ndarray).
        """
        H = self.cfg.initial_height
        H_STEP = self.cfg.initial_height_step
        R = self.cfg.initial_radius
        num_drones = self.cfg.num_drones
        xyzs = np.array([[R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP]
                         for i in range(num_drones)])
        rpys = np.array([[0, 0, i * (np.pi/2)/num_drones] for i in range(num_drones)])
        return xyzs, rpys

    def setup_waypoints(self):
        num_drones = self.cfg.num_drones
        control_freq_hz = self.cfg.control_freq_hz
        PERIOD = getattr(self.cfg, "trajectory_period", 1)
        NUM_WP = int(control_freq_hz * PERIOD)
        TARGET_POS = []
        for j in range(num_drones):
            drone_target_pos = self.path_function.get_waypoints(NUM_WP, j, num_drones, self.INIT_XYZS[j])
            TARGET_POS.append(drone_target_pos)
        wp_counters = np.array([int((i * NUM_WP / 6) % NUM_WP) for i in range(num_drones)])
        self.TARGET_POS = TARGET_POS
        self.wp_counters = wp_counters
        self.NUM_WP = NUM_WP

    def setup_data_and_planner(self):
        """
        Loads the latest data and sets up the planner.
        """
        numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                             if f.startswith('inputs_outputs') and f.endswith('.csv')]
        self.data = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')
        planner_config = drone_dpc_config()
        self.planner = DroneDPC(self.TARGET_POS[0], self.data, planner_config)
        self.initial_inputs = [deque(maxlen=planner_config.INITIALIZATION_HORIZON) for _ in
                               range(planner_config.NUM_INPUTS)]
        self.initial_outputs = [deque(maxlen=planner_config.INITIALIZATION_HORIZON) for _ in
                                range(planner_config.NUM_OUTPUTS)]

    def step_control(self, i: int, obs: Any, action: np.ndarray) -> None:
        """
        Control logic executed each simulation step.
        Override this in a subclass for specific experiment control.

        Args:
            i (int): Current simulation step index.
            obs (Any): Observations from the environment.
            action (np.ndarray): Action to be taken by the drones.
        """
        pass

    def log_step(self, i: int, obs: Any) -> None:
        """
        Log state and control information for each drone at current step.

        Args:
            i (int): Current step index.
            obs (Any): Current observations.
        """
        for j in range(self.cfg.num_drones):
            self.logger.log(
                drone=j,
                timestamp=i / self.env.CTRL_FREQ,
                state=obs[j],
                control=np.hstack(
                    [self.TARGET_POS[j][self.wp_counters[j], 0:2], self.INIT_XYZS[j, 2], self.INIT_RPYS[j, :], np.zeros(6)])
            )

    def render_step(self) -> None:
        """
        Render the simulation environment (if enabled).
        """
        self.env.render()

    def sync_step(self, i: int, start_time: float) -> None:
        """
        Synchronize simulation step timing if GUI is enabled.

        Args:
            i (int): Current simulation step index.
            start_time (float): Experiment start time.
        """
        if self.cfg.gui:
            sync(i, start_time, self.env.CTRL_TIMESTEP)

    def end_experiment(self) -> None:
        """
        Clean up environment, save logs, and optionally plot results.
        """
        self.env.close()
        self.logger.save_as_csv("dpc")
        if self.cfg.plot:
            self.logger.plot()

    def run(self) -> None:
        """
        Main experiment loop. Sets up environment, controllers, planner, runs simulation, and handles logging.
        """
        self.setup_environment()
        self.save_config()
        self.setup_controllers()
        self.setup_waypoints()
        self.setup_data_and_planner()
        action = np.zeros((self.cfg.num_drones, 4))
        start_time = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)

        for i in range(int(self.cfg.duration_sec * self.env.CTRL_FREQ)):
            self.step_control(i, obs, action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.log_step(i, obs)
            self.render_step()
            self.sync_step(i, start_time)
        self.end_experiment()