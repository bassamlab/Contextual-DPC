import os
import time
import numpy as np
from pathlib import Path
from typing import Any, Optional, Tuple, List, Deque


import matplotlib.pyplot as plt

# Simulation environment
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.utils import sync

# DeePC controller
from controller.drone_dpc.drone_position_controller import DronePositionController
from controller.drone_dpc.drone_attitude_controller import DroneAttitudeController
from dataset.trajectory_dataset import TrajectoryDataset

# paths
from util.paths import select_path, DroneSuperposedPath, PathFunction

# logging
from experiment.drone.drone_data_logger import CustomDroneLogger as DataLogger
from util.config_logger import configure_logging
import logging
topic = 'base_exp'

# hydra imports
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig


class BaseDroneExperiment:
    """
    Base class for drone experiments. Handles environment setup, controller and planner initialization,
    main experiment loop, logging, and configuration saving.
    """

    # ---- Attribute declarations for clarity and static analysis ----
    cfg: DictConfig
    log: logging.Logger

    # Environment / sim
    env: Optional[CtrlAviary]
    PYB_CLIENT: Optional[Any]  # pybullet client handle; library-specific, so Any is acceptable
    control_step_interval: float

    # Controllers
    position_ctrl: Optional[List[DronePositionController]]
    attitude_ctrl: Optional[List[DroneAttitudeController]]

    # Paths and waypoints
    path_function: Optional[PathFunction]
    INIT_XYZS: Optional[np.ndarray]   # shape: (num_drones, 3)
    INIT_RPYS: Optional[np.ndarray]   # shape: (num_drones, 3)
    TARGET_POS: Optional[List[np.ndarray]]  # per-drone waypoints, each shape: (NUM_WP, 3)
    wp_counters: Optional[np.ndarray]  # shape: (num_drones,), dtype=int
    NUM_WP: Optional[int]

    # Data/planner
    data_logger: Optional[DataLogger]
    data: Optional[np.ndarray]  # Prefer np.ndarray if data is always numeric arrays; otherwise refine
    planner: Optional[Any]      # If you have a planner Protocol, use it instead of Any

    # Logged buffers
    inputs: List[Any]           # If you know the element types, refine (e.g., List[float] or structured)
    outputs: List[Any]
    initial_inputs: Optional[List[Deque[float]]]   # typically [roll, pitch, yaw, thrust]
    initial_outputs: Optional[List[Deque[float]]]  # typically [x, y, z]

    # Crash detection
    crash_error_threshold: Optional[float]
    _stop_due_to_crash: bool
    _crash_time: Optional[float]
    _crash_step: Optional[int]

    # CLI progress
    last_progress_time: float

    def __init__(
        self,
        cfg: DictConfig,
    ) -> None:
        """
        Initialize experiment with config.

        Parameters:
        - cfg: hydra configuration (DictConfig)
        - preloaded_data: optional preloaded dataset to avoid re-reading disk
        """

        self.cfg = cfg

        # hydra runtime info (safe to read; avoids making assumptions about filesystem or heavy sim yet)
        hydra_cfg = HydraConfig.get()
        mode = hydra_cfg.mode
        print(f"[Base Experiment] Mode: performing experiment run {self.__class__.__name__}")

        # Select output directory depending on mode
        if mode.name == "MULTIRUN":
            self.output_folder = Path(hydra_cfg.runtime.output_dir)
            sweep_parent = Path(hydra_cfg.sweep.dir)
            print(f"[Base Experiment] -MULTIRUN Parent folder: {sweep_parent}")
            print(f"[Base Experiment] -MULTIRUN Current run folder: {self.output_folder}")
        else:
            self.output_folder = Path(hydra_cfg.runtime.output_dir)
            print(f"[Base Experiment] -SINGLE RUN Output folder: {self.output_folder}")

        # Initialize light-weight attributes
        self.log = logging.getLogger(topic)  # will be overridden in setup_logger
        self.env = None
        self.data_logger = None
        self.position_ctrl = None
        self.attitude_ctrl = None
        self.PYB_CLIENT = None

        # Path variables
        self.path_function = None
        self.INIT_XYZS = None
        self.INIT_RPYS = None
        self.TARGET_POS = None
        self.wp_counters = None
        self.NUM_WP = None

        # Data variables
        self.data = None
        self.planner = None
        self.inputs = []
        self.outputs = []
        self.initial_inputs = []    # set to [] for easier “truthiness” checks downstream
        self.initial_outputs = []

        # Crash handling variables
        self.crash_error_threshold = getattr(self.cfg.experiment, "crash_error_threshold", None)
        self._stop_due_to_crash = False
        self._crash_time = None
        self._crash_step = None

        self.last_progress_time = -1.0

        # Control targets with concrete types
        self.target_rpy = np.zeros(3, dtype=float)
        self.target_thrust = 0.0

        # Reading config variables
        self.control_step_interval = self.cfg.experiment.control_freq_hz / self.cfg.experiment.planner_freq_hz

    def run(self) -> None:
        """
        Main experiment loop. Sets up environment, controllers, planner, runs simulation, and handles logging.
        """
        print("[Base Experiment] Starting experiment run...")
        # experiment setup
        self.setup_logger()
        self.log.info('Setting up environment, controller and data...')
        self.setup_environment()
        self.setup_controllers()
        self.setup_data_and_planner()

        # initial step
        self.log.info('performing initial simulation step')
        action = np.zeros((self.cfg.experiment.num_drones, 4))
        environment_start_time = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)

        self.log.info('Entering main simulation loop...')
        final_i = int(self.cfg.experiment.duration_sec * self.env.CTRL_FREQ)
        for i in range(final_i):
            start_time = time.time()
            self.cli_update(start_time, i, final_i)
            action = self.step_control(i, obs, action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.disturbance_step(obs, action) # todo is this implementation of disturbance correct?
            self.log_step(i, obs)
            self.render_step()
            self.sync_step(i, environment_start_time)
            dt = (time.time() - start_time)
            self.data_logger.stats_log({'[EXP]_env_timestep': dt})
            if self._stop_due_to_crash:
                self.log.warning(f"[WARN] Stopping simulation early due to crash detection at step {self._crash_step}, sim_time={self._crash_time:.3f}s")
                break # stopping simulation loop
        self.end_experiment()
        self.log.info('Experiment finished')

    # ------------------ Update method ------------------
    def cli_update(self, start_time, i, final_i):
        settings = self.cfg.get('progress_bar')
        if not settings.get('value', False):
            return
        if start_time < self.last_progress_time:
            return
        self.last_progress_time = start_time
        frac = i / final_i
        percent = frac * 100
        bar_width = settings.get('bar_width', 20)

        # Build the bar
        filled = int(round(bar_width * frac))
        bar = "█" * filled + "─" * (bar_width - filled)

        # Compose line; use carriage return for in-place update
        line = f"\rSimulation progress: |{bar}| {percent:6.2f}% ({i}/{final_i})"

        # Print; newline only at completion
        end = "\n" if i >= final_i else ""
        print(line, end=end, flush=True)

    # ------------------ Setup Methods ------------------
    def setup_logger(self) -> None:
        """
        setup the data and experiment logger
        """
        os.makedirs(self.output_folder, exist_ok=True)

        # --- Experiment logger setup ----
        logger_config = self.cfg.get("logger", {})
        log_root = logger_config.get("log_root", 'logs')
        root_dir = Path(self.output_folder, log_root)
        console_level = logger_config.get("console_level", "INFO")
        topics = logger_config.get("topics", ['log'])
        configure_logging(topics=topics, log_root=root_dir, level=console_level)
        self.log = logging.getLogger(topic)

        # --- Data logger setup ---
        self.data_logger = DataLogger(
            logging_freq_hz=self.cfg.experiment.control_freq_hz,
            num_drones=self.cfg.experiment.num_drones,
            output_folder=str(self.output_folder),
            colab=self.cfg.experiment.colab
        )
        self.data_logger.add_tracked_stats(['[EXP]_control_time', '[EXP]_env_timestep', '[EXP]_crash_time', '[EXP]_crash_step', '[EXP]_crash_total_error', '[CTRL]_target_thrust'])

    def setup_environment(self) -> None:
        """
        Now: create path function and waypoints FIRST, adjust initial positions to the first waypoint
        (and apply minimal_height lifting if configured), then construct the CtrlAviary with those
        initial positions.
        """
        self.log.info("Setting up environment and logger (path & waypoints first)...")

        # instantiate path generator
        self.setup_path_function()

        # generate waypoints (this will also set self.INIT_XYZS and self.INIT_RPYS)
        self.setup_waypoints()

        self.log.info(f"Initial positions (after waypoint alignment): {self.INIT_XYZS}")
        self.log.info(f"Initial orientations: {self.INIT_RPYS}")

        # Now that INIT_XYZS / INIT_RPYS are set, create the environment
        self.env = CtrlAviary(
            drone_model=DroneModel(self.cfg.experiment.drone),
            num_drones=self.cfg.experiment.num_drones,
            initial_xyzs=self.INIT_XYZS,
            initial_rpys=self.INIT_RPYS,
            physics=Physics(self.cfg.experiment.physics),
            neighbourhood_radius=10,
            pyb_freq=self.cfg.experiment.simulation_freq_hz,
            ctrl_freq=self.cfg.experiment.control_freq_hz,
            gui=self.cfg.experiment.gui,
            record=self.cfg.experiment.record_video,
            obstacles=self.cfg.experiment.obstacles,
            user_debug_gui=self.cfg.experiment.user_debug_gui
        )
        self.PYB_CLIENT = self.env.getPyBulletClient()


    def setup_path_function(self):
        """
        Instantiate the correct PathFunction subclass for waypoints.
        Extend to support more path types.
        """
        self.log.info('Setup path function')
        path_type = getattr(self.cfg.experiment, "path_type", "DroneCircularPath")
        if path_type == "DroneSuperposedPath": #special case for superposed path
            params = getattr(self.cfg.path, "DroneSuperposedPath", {})
            sin_params = getattr(self.cfg.path, "random_sine_superposition", {})
            spherical_params = getattr(self.cfg.path, "random_spherical", {})
            self.path_function = DroneSuperposedPath(
                sine_params=sin_params,
                spherical_params=spherical_params,
                sine_scale=params.get("sine_scale", 1.0), spherical_scale=params.get("spherical_scale", 1.0))
            self.log.info(f"Path function {path_type} successfully loaded.")
            return
        else:
            try:
                params = getattr(self.cfg.path, path_type, {})
                self.path_function = select_path(path_type, **params)
                self.log.info(f"Path function {path_type} successfully loaded.")
                return
            except Exception:
                self.log.warning(f"Failed to load path function {path_type}. Using DroneCircularPath instead.")
                raise ValueError(f"Unknown path_type: {path_type}")

    def setup_controllers(self) -> None:
        """
        Initialize position and attitude controllers for each drone.
        """
        self.log.info("Initializing controllers...")
        drone = DroneModel(self.cfg.experiment.drone)
        num_drones = self.cfg.experiment.num_drones
        self.position_ctrl = [DronePositionController(drone_model=drone) for _ in range(num_drones)]
        self.attitude_ctrl = [DroneAttitudeController(drone_model=drone) for _ in range(num_drones)]

    def make_initial_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Default circular initial positions and orientations
        """
        self.log.info("Making default initial positions (for RPYS / defaults)...")

        H = self.cfg.experiment.initial_height
        H_STEP = self.cfg.experiment.initial_height_step
        R = self.cfg.experiment.initial_radius
        num_drones = self.cfg.experiment.num_drones

        xyzs = np.array([
            [R * np.cos((i / 6) * 2 * np.pi + np.pi / 2),
             R * np.sin((i / 6) * 2 * np.pi + np.pi / 2) - R,
             H + i * H_STEP]
            for i in range(num_drones)
        ], dtype=float)

        rpys = np.array([[0.0, 0.0, i * (np.pi / 2) / num_drones] for i in range(num_drones)], dtype=float)

        for j in range(num_drones):
            self.log.debug(f"[DEBUG] drone={j} default_xyz={xyzs[j].tolist()} default_rpy={rpys[j].tolist()}")

        return xyzs, rpys

    def setup_waypoints(self):
        """
        Generate TARGET_POS for each drone, then:
          - get default initial positions first (INIT_XYZS / INIT_RPYS),
          - shift each drone's waypoint trajectory so waypoint[0] == INIT_XYZS[drone],
          - enforce minimal_height by lifting the whole trajectory if needed and raising INIT_XYZS z by same delta,
          - set TARGET_POS, NUM_WP, wp_counters.
        This preserves alignment between the environment initial positions and the first waypoint.
        """
        self.log.info("Setting up waypoints (align waypoints to initial positions)...")

        num_drones = self.cfg.experiment.num_drones
        control_freq_hz = self.cfg.experiment.control_freq_hz
        duration = self.cfg.experiment.duration_sec
        NUM_WP = int(control_freq_hz * duration + self.cfg.controller.prediction_horizon)
        minimal_height = getattr(self.cfg.experiment, "minimal_height", None)

        # Determine default initial positions and orientations first
        default_xyzs, default_rpys = self.make_initial_positions()
        # Use these as the starting initial positions (may be adjusted below if minimal_height forces a lift)
        init_xyzs = default_xyzs.copy()
        init_rpys = default_rpys.copy()

        TARGET_POS = []
        for j in range(num_drones):
            raw = np.array(self.path_function.get_waypoints(NUM_WP, j, num_drones, self.cfg), dtype=float)
            drone_xyzs = raw[:, 0:3] if (raw.ndim == 2 and raw.shape[1] >= 3) else raw.reshape((-1, 3))

            # Shift trajectory so its first waypoint equals the chosen initial position
            offset = init_xyzs[j] - drone_xyzs[0]
            drone_xyzs = drone_xyzs + offset

            # Enforce minimal_height by lifting entire trajectory if any z < minimal_height.
            # Also raise init_xyzs z by the same delta so init remains aligned with waypoint[0].
            if minimal_height is not None:
                min_z = float(drone_xyzs[:, 2].min())
                if min_z < float(minimal_height):
                    delta = float(minimal_height) - min_z
                    drone_xyzs[:, 2] += delta
                    init_xyzs[j, 2] += delta
                    self.log.info(f"drone={j} lifted by {delta:.3f}"
                                  f" to respect minimal_height={minimal_height} (after alignment)")

            preview_n = min(3, drone_xyzs.shape[0])
            preview = [list(map(float, drone_xyzs[k])) for k in range(preview_n)]
            self.log.info(f"[DEBUG] drone={j} waypoints_shape={drone_xyzs.shape} "
                          f"preview_first_{preview_n}={preview}")
            self.log.info(f"[DEBUG] drone={j} final_init_xyz={init_xyzs[j].tolist()}")

            TARGET_POS.append(drone_xyzs)

        # Assign fields back to the experiment
        self.TARGET_POS = TARGET_POS
        self.NUM_WP = NUM_WP
        self.wp_counters = np.zeros(num_drones, dtype=int)
        self.INIT_XYZS = init_xyzs
        self.INIT_RPYS = init_rpys

        self.log.info(f"NUM_WP={self.NUM_WP} wp_counters={self.wp_counters.tolist()}")

    def setup_data_and_planner(self):
        """
        Loads dataset (if present). Do NOT instantiate planner here; experiment should create planners
        and pass self.run_logger into them.
        """
        self.log.info("Setting up data (planner creation is done by the experiment class).")
        trajectory_dataset = TrajectoryDataset(cfg=self.cfg)
        self.data, log = trajectory_dataset.find_compatible_processed_data(self.cfg, self.cfg.experiment.get("train_data", None))
        self.initial_inputs = []
        self.initial_outputs = []

    # ------------------ Control Step Methods ------------------

    def step_control(self, i: int, obs: Any, action: np.ndarray):
        """
        Main control step template.
        Calls overridable hooks for pre, main, and post step logic.
        Subclasses should override these hooks, not this method.
        """
        for j in range(self.cfg.experiment.num_drones):
            self.pre_step_control(i, j, obs, action)
            if i % self.control_step_interval == 0:
                start_time = time.time()
                self.target_rpy, self.target_thrust = self.main_step_control(i, j, obs, action) #todo make results compatible with multiple drones
                dt = (time.time() - start_time)
                if getattr(self, "data_logger", None) is not None:
                    self.data_logger.stats_log({'[EXP]_control_time': dt})
                self.post_step_control(i, j, obs, action)
                self.wp_counters[j] = self.wp_counters[j] + 1 if self.wp_counters[j] < (self.NUM_WP - 1) else 0

            # step in intermediate controller
            action[j, :] = self.attitude_ctrl[j].computeRPM(
                control_timestep=self.env.CTRL_TIMESTEP,
                cur_quat=obs[j][3:7],
                thrust=self.target_thrust,
                target_rpy=self.target_rpy,
            )
            return action

    def pre_step_control(self, i: int, j: int, obs: Any, action: np.ndarray) -> None:
        """
        Hook for pre-control logic (e.g., noise, wind).
        Subclasses override as needed.
        """
        pass

    def main_step_control(self, i: int, j: int, obs: Any, action: np.ndarray):
        """
        Main control logic.
        Subclasses override to implement experiment-specific controllers/planners.
        """
        target_rpy = np.zeros(3)
        target_thrust = 0.0
        return target_rpy, target_thrust

    def post_step_control(self, i: int, j: int, obs, action) -> None:
        """
        Hook for post-control logic (e.g., logging, saving, data collection).
        Subclasses override as needed.
        """
        if i % self.control_step_interval == 0:
            try:
                # guard against initialization lists being empty when no data present
                if self.initial_inputs and len(self.initial_inputs) >= 4:
                    self.initial_inputs[0].append(self.target_rpy[0])
                    self.initial_inputs[1].append(self.target_rpy[1])
                    self.initial_inputs[2].append(self.target_rpy[2])
                    self.initial_inputs[3].append(self.target_thrust)
                if self.initial_outputs and len(self.initial_outputs) >= 3:
                    self.initial_outputs[0].append(obs[j][0])
                    self.initial_outputs[1].append(obs[j][1])
                    self.initial_outputs[2].append(obs[j][2])
            except:
                raise self.log.warning("post_step_control logging append failed")
        return

    def disturbance_step(self, obs, action):
        """"
        Optional step to introduce disturbances (e.g., wind).
        """
        pass

    def log_step(self, i: int, obs: Any) -> None:
        """
        Log state and control information for each drone at current step.
        Also performs optional crash detection based on configured threshold.
        """
        if i % 10 == 0:
            self.log.info(f"Step {i}: log_step called. obs: {obs}")

        total_squared_position_error = 0.0
        for j in range(self.cfg.experiment.num_drones):
            try:
                current_ref = None
                try:
                    current_ref = self.TARGET_POS[j][self.wp_counters[j]]
                except Exception:
                    current_ref = None

                self.data_logger.log(
                    drone=j,
                    timestamp=i / self.env.CTRL_FREQ,
                    state=obs[j],
                    control=np.hstack(
                        [current_ref if current_ref is not None else np.zeros(3),  # ref pos xyz
                         np.zeros(3),  # ref velocity xyz
                         self.target_rpy,  # ref rpy
                         np.zeros(3)]), # ref velocity rpy]
                    extra_data={'[CTRL]_target_thrust': self.target_thrust}
                )

                # accumulate squared position error if we have targets
                if current_ref is not None:
                    pos = np.array(obs[j][0:3], dtype=float)
                    refpos = np.array(current_ref, dtype=float)
                    err = np.linalg.norm(pos - refpos)
                    total_squared_position_error += float(err * err)
            except Exception:
                # continue even if logging one drone fails
                self.log.warning("data_logger.log() failed", extra={"t": i, "drone": j})

        if (self.crash_error_threshold is not None) and (total_squared_position_error > float(self.crash_error_threshold)):
            # record crash metadata
            sim_time = i / self.env.CTRL_FREQ if getattr(self, "env", None) and getattr(self.env, "CTRL_FREQ", None) else None
            self._stop_due_to_crash = True
            self._crash_time = float(sim_time) if sim_time is not None else time.time()
            self._crash_step = int(i)
            # log and attempt to save immediately to stats
            self.log.warning(
                f"Crash detection triggered: total_squared_position_error={total_squared_position_error:.3f} > "
                f"threshold={self.crash_error_threshold}",
                extra={"t": i, "total_squared_position_error":total_squared_position_error, "threshold": self.crash_error_threshold},
            )
            try:
                if getattr(self, "data_logger", None) is not None:
                    # save crash time & error value to tracked stats so they end up in saved results
                    self.data_logger.stats_log({'[EXP]_crash_time': self._crash_time, '[EXP]_crash_step': self._crash_step, '[EXP]_crash_total_error': total_squared_position_error})
            except Exception:
                self.log.warning("Failed to write crash info to data_logger.stats_log()")


    def render_step(self) -> None:
        """
        Render the simulation environment (if enabled).
        """
        if self.cfg.experiment.render:
            self.log.info("Rendering environment...")
            self.env.render()

    def sync_step(self, i: int, start_time: float) -> None:
        """
        Synchronize simulation step timing if GUI is enabled.
        """
        if self.cfg.experiment.gui:
            if i % 50 == 0:
                self.log.info(f"Syncing step {i} at {time.time()-start_time:.3f}s")
            sync(i, start_time, self.env.CTRL_TIMESTEP)

    def end_experiment(self) -> None:
        """
        Clean up environment, save logs, and optionally plot results.
        Additional aggressive cleanup to avoid memory leaks across multirun in the same process.
        """
        self.log.info('Ending experiment. Saving logs and plotting if requested.')
        try :
            self.env.close()
        except Exception:
            pass

        if self.cfg.experiment.save_flight:
            try:
                # If we stopped early due to crash, include that info in the filename or stats already recorded
                self.data_logger.save_as_csv(self.__class__.__name__)
            except Exception:
                self.log.warning("Failed to save flight CSV")

        if self.cfg.experiment.save_stats:
            try:
                self.data_logger.save_stats()  # only save the resulting stats
            except Exception:
                self.log.warning("Failed to save stats")

        if self.cfg.experiment.plot_drone_trajectories:
            try:
                self.data_logger.plot()
            except Exception:
                self.log.warning("Failed to plot trajectories")

        try:
            self.data_logger.close()
        except Exception:
            pass

        # Close any matplotlib figures that might have been created
        try:
            plt.close("all")
        except Exception:
            pass

        print("Experiment ended.")