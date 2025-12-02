import os
import time
from collections import deque
from typing import Any, Optional, Tuple, List
import numpy as np
import gc
from pathlib import Path

import matplotlib.pyplot as plt

# data loading
from controllers.DataProcessing.loading import find_compatible_processed_data

# Simulation environment
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.utils import sync

# DeePC controller
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController

# paths
from experiment.paths import *

# logging
from experiment.custom_logger import CustomLogger as DataLogger
from experiment.central_logger import setup_logging, get_logger, stop_logging
import uuid

# hydra imports
import hydra
import logging as hydralog
from omegaconf import OmegaConf, DictConfig
from hydra.core.hydra_config import HydraConfig


class BaseDroneExperiment:
    """
    Base class for drone experiments. Handles environment setup, controller and planner initialization,
    main experiment loop, logging, and configuration saving.
    """
    name = "base_drone_experiment"

    def __init__(self, cfg: DictConfig, preloaded_data: Optional[np.ndarray] = None):
        """
        Initialize experiment with config.

        New optional parameter:
        - preloaded_data: an already-loaded numpy array of the dataset (so setup_data_and_planner won't re-read it).
        """
        self.cfg: DictConfig = cfg  # saving the config
        # Retrieve Hydra runtime info
        hydra_cfg = HydraConfig.get()
        mode = hydra_cfg.mode

        # Select output directory depending on mode
        if mode.name == "MULTIRUN":
            # For multirun jobs, each child has its own folder
            self.output_folder = Path(hydra_cfg.runtime.output_dir)
            sweep_parent = Path(hydra_cfg.sweep.dir)  # common parent for all runs
            print(f"[MULTIRUN] Parent folder: {sweep_parent}")
            print(f"[MULTIRUN] Current run folder: {self.output_folder}")
        else:
            # For normal single runs
            self.output_folder = Path(hydra_cfg.runtime.output_dir)
            print(f"[SINGLE RUN] Output folder: {self.output_folder}")

        self.log = hydralog.getLogger(__name__)
        self.verbose: bool = getattr(cfg, "verbose", False)

        # Control environment variables
        self.env: Optional[CtrlAviary] = None
        self.data_logger: Optional[DataLogger] = None
        self.position_ctrl: Optional[List[DronePositionController]] = None
        self.attitude_ctrl: Optional[List[DroneAttitudeController]] = None
        self.PYB_CLIENT: Optional[Any] = None
        self.path_function: PathFunction = None
        self.INIT_XYZS: Optional[np.ndarray] = None
        self.INIT_RPYS: Optional[np.ndarray] = None
        self.TARGET_POS: Optional[Any] = None
        self.wp_counters: Optional[Any] = None
        self.NUM_WP: Optional[Any] = None
        # self.data may be set from preloaded_data or by reading
        self.data: Optional[Any] = preloaded_data
        self.planner: Optional[Any] = None

        # Standardized data structures for logging and planner inputs
        self.inputs: List = []
        self.outputs: List = []
        self.initial_inputs: Optional[List[deque]] = []
        self.initial_outputs: Optional[List[deque]] = []

        self.verbose = cfg.verbose

        self.crash_error_threshold = getattr(self.cfg.experiment, "crash_error_threshold", None)

        # Internal crash state
        self._stop_due_to_crash: bool = False
        self._crash_time: Optional[float] = None
        self._crash_step: Optional[int] = None

    def run(self) -> None:
        """
        Main experiment loop. Sets up environment, controllers, planner, runs simulation, and handles logging.
        """
        if self.verbose:
            print("[INFO] Starting experiment run...")
        # experiment setup
        self.setup_logger()
        self.setup_environment()
        self.setup_controllers()
        self.setup_data_and_planner()

        # initial step
        action = np.zeros((self.cfg.experiment.num_drones, 4))
        environment_start_time = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.verbose:
            print("[INFO] Entering main loop...")
        for i in range(int(self.cfg.experiment.duration_sec * self.env.CTRL_FREQ)):
            start_time = time.time()
            action = self.step_control(i, obs, action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.disturbance_step(obs, action)
            self.log_step(i, obs)
            if self._stop_due_to_crash:
                if self.verbose:
                    print(f"[WARN] Stopping simulation early due to crash detection at step {self._crash_step}, sim_time={self._crash_time:.3f}s")
                break

            self.render_step()
            self.sync_step(i, environment_start_time)
            dt = (time.time() - start_time)
            # guard: data_logger may not exist
            if getattr(self, "data_logger", None) is not None:
                self.data_logger.stats_log({'[EXP] env_timestep': dt})
        self.end_experiment()
        if self.verbose:
            print("[INFO] Experiment finished.")

    # ------------------ Setup Methods ------------------
    def setup_logger(self) -> None:
        """
        Create run metadata, initialize centralized logging, and expose a base run logger for experiment
        and controllers to use. This intentionally exposes a plain logging.Logger instance (no adapter),
        since run_meta is injected by the central logger filter.
        """
        # --- create run metadata and save config snapshot ---
        run_id = str(uuid.uuid4())
        os.makedirs(self.output_folder, exist_ok=True)
        try:
            cfg_path = os.path.join(self.output_folder, "run_config.yaml")
            with open(cfg_path, "w") as f:
                f.write(OmegaConf.to_yaml(self.cfg, resolve=True))
        except Exception:
            cfg_path = None

        run_meta = {
            "run_id": run_id,
            "hydra_run_dir": str(self.output_folder),
            "config_path": cfg_path,
            "experiment": getattr(self.cfg, "experiment", None),
            "seed": getattr(self.cfg, "seed", None),
        }

        # Defensive logging cleanup: attempt to remove previous handlers to avoid accumulation.
        try:
            stop_logging()
        except Exception:
            pass

        # initialize centralized logging (experiment/central_logger.setup_logging)
        logging_cfg = getattr(self.cfg, "logging", {})
        setup_logging(logging_cfg, run_meta, str(self.output_folder))

        # expose a base logger (plain Logger) for experiment to pass into components
        self.log = get_logger(f"experiment.{self.name}")

        # Keep env CSV/time-series logger separate
        self.data_logger = DataLogger(
            logging_freq_hz=self.cfg.experiment.control_freq_hz,
            num_drones=self.cfg.experiment.num_drones,
            output_folder=str(self.output_folder),
            colab=self.cfg.experiment.colab,
        )
        self.data_logger.add_tracked_stats(['[EXP] control_time', '[EXP] env_timestep','[EXP] crash_time', '[EXP] crash_step', '[EXP] crash_total_error','[CTRL] target_thrust'])

    def setup_environment(self) -> None:
        """
        Now: create path function and waypoints FIRST, adjust initial positions to the first waypoint
        (and apply minimal_height lifting if configured), then construct the CtrlAviary with those
        initial positions.
        """
        if self.verbose:
            print("[INFO] Setting up environment and logger (path & waypoints first)...")

        # instantiate path generator
        self.setup_path_function()

        # generate waypoints (this will also set self.INIT_XYZS and self.INIT_RPYS)
        self.setup_waypoints()

        if self.verbose:
            print(f"[INFO] Initial positions (after waypoint alignment): {self.INIT_XYZS}")
            print(f"[INFO] Initial orientations: {self.INIT_RPYS}")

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
        self.control_step_interval = self.cfg.experiment.control_freq_hz / self.cfg.experiment.planner_freq_hz

    def setup_path_function(self):
        """
        Instantiate the correct PathFunction subclass for waypoints.
        Extend to support more path types.
        """
        # Todo make this an imported function from paths and consistent with import of paths
        path_type = getattr(self.cfg.experiment, "path_type", "circular")
        if path_type == "circular":
            params = getattr(self.cfg.path, "circular", {})
            self.path_function = DroneCircularPath(**params)
        elif path_type == "stationary":
            pass  # stationary does not have any parameters
        elif path_type == "random_spherical":
            params = getattr(self.cfg.path, "random_spherical", {})
            self.path_function = DroneRandomSphericalPath(**params)
        elif path_type == "random_sine_superposition":
            params = getattr(self.cfg.path, "random_sine_superposition", {})
            self.path_function = DroneRandomSineSuperpositionPath(**params)
        elif path_type == "DroneSuperposedPath":
            params = getattr(self.cfg.path, "DroneSuperposedPath", {})
            sin_params = getattr(self.cfg.path, "random_sine_superposition", {})
            spherical_params = getattr(self.cfg.path, "random_spherical", {})
            self.path_function = DroneSuperposedPath(
                sine_params=sin_params,
                spherical_params=spherical_params,
                sine_scale=params.get("sine_scale", 1.0), spherical_scale=params.get("spherical_scale", 1.0))
        elif path_type == "DronePerlinSphericalPath":
            params = getattr(self.cfg.path, "DronePerlinSphericalPath", {})
            self.path_function = DronePerlinSphericalPath(**params)
        else:
            raise ValueError(f"Unknown path_type: {path_type}")

    def setup_controllers(self) -> None:
        """
        Initialize position and attitude controllers for each drone.
        """
        if self.verbose:
            print("[INFO] Initializing controllers...")
        drone = DroneModel(self.cfg.experiment.drone)
        num_drones = self.cfg.experiment.num_drones
        self.position_ctrl = [DronePositionController(drone_model=drone) for _ in range(num_drones)]
        self.attitude_ctrl = [DroneAttitudeController(drone_model=drone) for _ in range(num_drones)]
        if self.verbose:
            print("[INFO] Controllers initialized.")

    def make_initial_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Default circular initial positions and orientations
        """
        if self.verbose:
            print("[INFO] Making default initial positions (for RPYS / defaults)...")

        H = self.cfg.experiment.initial_height
        H_STEP = self.cfg.experiment.initial_height_step
        R = self.cfg.experiment.initial_radius
        num_drones = self.cfg.experiment.num_drones

        self.target_rpy = np.zeros(3)
        self.target_thrust = 0.0

        xyzs = np.array([
            [R * np.cos((i / 6) * 2 * np.pi + np.pi / 2),
             R * np.sin((i / 6) * 2 * np.pi + np.pi / 2) - R,
             H + i * H_STEP]
            for i in range(num_drones)
        ], dtype=float)

        rpys = np.array([[0.0, 0.0, i * (np.pi / 2) / num_drones] for i in range(num_drones)], dtype=float)

        if self.verbose:
            for j in range(num_drones):
                print(f"[DEBUG] drone={j} default_xyz={xyzs[j].tolist()} default_rpy={rpys[j].tolist()}")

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
        if self.verbose:
            print("[INFO] Setting up waypoints (align waypoints to initial positions)...")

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
                    if self.verbose:
                        print(
                            f"[INFO] drone={j} lifted by {delta:.3f} to respect minimal_height={minimal_height} (after alignment)")

            if self.verbose:
                preview_n = min(3, drone_xyzs.shape[0])
                preview = [list(map(float, drone_xyzs[k])) for k in range(preview_n)]
                print(f"[DEBUG] drone={j} waypoints_shape={drone_xyzs.shape} preview_first_{preview_n}={preview}")
                print(f"[DEBUG] drone={j} final_init_xyz={init_xyzs[j].tolist()}")

            TARGET_POS.append(drone_xyzs)

        # Assign fields back to the experiment
        self.TARGET_POS = TARGET_POS
        self.NUM_WP = NUM_WP
        self.wp_counters = np.zeros(num_drones, dtype=int)
        self.INIT_XYZS = init_xyzs
        self.INIT_RPYS = init_rpys

        if self.verbose:
            print(f"[INFO] NUM_WP={self.NUM_WP} wp_counters={self.wp_counters.tolist()}")

    def setup_data_and_planner(self):
        """
        Loads dataset (if present). Do NOT instantiate planner here; experiment should create planners
        and pass self.run_logger into them.
        """
        if self.verbose:
            print("[INFO] Setting up data (planner creation is done by the experiment class).")
        self.data, log = find_compatible_processed_data(self.cfg, self.cfg.experiment.get("train_data", None))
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
                    self.data_logger.stats_log({'[EXP] control_time': dt})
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
            except Exception:
                # be defensive: don't fail experiment due to logging buffer problems
                if self.verbose:
                    print("[WARN] post_step_control logging append failed")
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
        if self.verbose and i % 10 == 0:
            print(f"[INFO] Step {i}: log_step called. obs: {obs}")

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
                    extra_data={'[CTRL] target_thrust': self.target_thrust}
                )

                # accumulate squared position error if we have targets
                if current_ref is not None:
                    pos = np.array(obs[j][0:3], dtype=float)
                    refpos = np.array(current_ref, dtype=float)
                    err = np.linalg.norm(pos - refpos)
                    total_squared_position_error += float(err * err)
            except Exception:
                # continue even if logging one drone fails
                self.log.exception("data_logger.log() failed", extra={"t": i, "drone": j})

        if (self.crash_error_threshold is not None) and (total_squared_position_error > float(self.crash_error_threshold)):
            # record crash metadata
            sim_time = i / self.env.CTRL_FREQ if getattr(self, "env", None) and getattr(self.env, "CTRL_FREQ", None) else None
            self._stop_due_to_crash = True
            self._crash_time = float(sim_time) if sim_time is not None else time.time()
            self._crash_step = int(i)
            # log and attempt to save immediately to stats
            self.log.warning(
                f"Crash detection triggered: total_squared_position_error={total_squared_position_error:.3f} > threshold={self.crash_error_threshold}",
                extra={"t": i, "total_squared_position_error": total_squared_position_error, "threshold": self.crash_error_threshold}
            )

            try:
                if getattr(self, "data_logger", None) is not None:
                    # save crash time & error value to tracked stats so they end up in saved results
                    self.data_logger.stats_log({'[EXP] crash_time': self._crash_time, '[EXP] crash_step': self._crash_step, '[EXP] crash_total_error': total_squared_position_error})
            except Exception:
                self.log.exception("Failed to write crash info to data_logger.stats_log()")


    def render_step(self) -> None:
        """
        Render the simulation environment (if enabled).
        """
        if self.cfg.experiment.render:
            if self.verbose:
                print("[INFO] Rendering environment...")
            self.env.render()

    def sync_step(self, i: int, start_time: float) -> None:
        """
        Synchronize simulation step timing if GUI is enabled.
        """
        if self.cfg.experiment.gui:
            if self.verbose and i % 50 == 0:
                print(f"[INFO] Syncing step {i} at {time.time()-start_time:.3f}s")
            sync(i, start_time, self.env.CTRL_TIMESTEP)

    def end_experiment(self) -> None:
        """
        Clean up environment, save logs, and optionally plot results.
        Additional aggressive cleanup to avoid memory leaks across multirun in the same process.
        """
        if self.verbose: #self.verbose:
            print("[INFO] Ending experiment. Saving logs and plotting if requested.")
        # Close env first (should free PyBullet client)
        try :
            self.env.close()
        except Exception:
            pass

        if self.cfg.experiment.save_flight:
            try:
                # If we stopped early due to crash, include that info in the filename or stats already recorded
                self.data_logger.save_as_csv(self.name)
            except Exception:
                self.log.exception("Failed to save flight CSV")

        if self.cfg.experiment.save_stats:
            try:
                # Ensure crash metadata is present in final stats if crash occurred and wasn't saved earlier
                if self._stop_due_to_crash and getattr(self, "data_logger", None) is not None:
                    try:
                        self.data_logger.stats_log({'[EXP] crash_time': self._crash_time, '[EXP] crash_step': self._crash_step, '[EXP] crash_triggered': True})
                    except Exception:
                        pass
                self.data_logger.save_stats()  # only save the resulting stats
            except Exception:
                self.log.exception("Failed to save stats")

        if self.cfg.experiment.plot_trajectories:
            try:
                self.data_logger.plot()
            except Exception:
                self.log.exception("Failed to plot trajectories")

        try:
            self.data_logger.close()
        except Exception:
            pass

        # Close any matplotlib figures that might have been created
        try:
            plt.close("all")
        except Exception:
            pass

        # Stop centralized logging (flush & close) - this should remove handlers added by setup_logging
        try:
            stop_logging()
        except Exception:
            # fallback: remove handlers manually
            try:
                root = hydralog.getLogger()
                for h in list(root.handlers):
                    try:
                        h.flush()
                        h.close()
                    except Exception:
                        pass
                root.handlers = []
            except Exception:
                pass

        # Force a GC pass to free memory now
        try:
            gc.collect()
        except Exception:
            pass

        if self.verbose:
            print("[INFO] Experiment ended.")