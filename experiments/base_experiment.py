from datetime import datetime
import os
import time
from collections import deque
from typing import Any, Optional, Tuple, List
import numpy as np
import gc
from pathlib import Path
import logging as hydralog
import matplotlib.pyplot as plt

from controllers.data_processing import preprocess_data
import yaml
# Simulation environment
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.utils import sync

# DeePC controller
from controllers.data_processing import read_data
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController

# paths
from experiments.paths import *

# logging
from experiments.custom_logger import CustomLogger as DataLogger
from experiments.central_logger import setup_logging, get_logger, stop_logging
import uuid

# hydra imports
import hydra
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
        self.setup_waypoints()
        self.setup_data_and_planner()

        # initial step
        action = np.zeros((self.cfg.experiments.num_drones, 4))
        environment_start_time = time.time()
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.verbose:
            print("[INFO] Entering main loop...")
        for i in range(int(self.cfg.experiments.duration_sec * self.env.CTRL_FREQ)):
            start_time = time.time()
            action = self.step_control(i, obs, action)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.disturbance_step(obs, action)
            self.log_step(i, obs)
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
        Create run metadata, initialize centralized logging, and expose a base run logger for experiments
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

        # initialize centralized logging (experiments/central_logger.setup_logging)
        logging_cfg = getattr(self.cfg, "logging", {})
        setup_logging(logging_cfg, run_meta, str(self.output_folder))

        # expose a base logger (plain Logger) for experiments to pass into components
        self.log = get_logger(f"experiment.{self.name}")

        # Keep env CSV/time-series logger separate
        self.data_logger = DataLogger(
            logging_freq_hz=self.cfg.experiments.control_freq_hz,
            num_drones=self.cfg.experiments.num_drones,
            output_folder=str(self.output_folder),
            colab=self.cfg.experiments.colab,
        )
        self.data_logger.add_tracked_stats(['[EXP] control_time', '[EXP] env_timestep'])

    def setup_environment(self) -> None:
        """
        Set up the simulation environment and logger.
        """
        if self.verbose:
            print("[INFO] Setting up environment and logger...")
        self.INIT_XYZS, self.INIT_RPYS = self.make_initial_positions()
        if self.verbose:
            print(f"[INFO] Initial positions: {self.INIT_XYZS}")
            print(f"[INFO] Initial orientations: {self.INIT_RPYS}")
        self.env = CtrlAviary(
            drone_model=DroneModel(self.cfg.experiments.drone),
            num_drones=self.cfg.experiments.num_drones,
            initial_xyzs=self.INIT_XYZS,
            initial_rpys=self.INIT_RPYS,
            physics=Physics(self.cfg.experiments.physics),
            neighbourhood_radius=10,
            pyb_freq=self.cfg.experiments.simulation_freq_hz,
            ctrl_freq=self.cfg.experiments.control_freq_hz,
            gui=self.cfg.experiments.gui,
            record=self.cfg.experiments.record_video,
            obstacles=self.cfg.experiments.obstacles,
            user_debug_gui=self.cfg.experiments.user_debug_gui
        )
        self.PYB_CLIENT = self.env.getPyBulletClient()

        self.setup_path_function()
        self.control_step_interval = self.cfg.experiments.control_freq_hz / self.cfg.experiments.planner_freq_hz

    def setup_path_function(self):
        """
        Instantiate the correct PathFunction subclass for waypoints.
        Extend to support more path types.
        """
        path_type = getattr(self.cfg.experiments, "path_type", "circular")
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
        else:
            raise ValueError(f"Unknown path_type: {path_type}")

    def setup_controllers(self) -> None:
        """
        Initialize position and attitude controllers for each drone.
        """
        if self.verbose:
            print("[INFO] Initializing controllers...")
        drone = DroneModel(self.cfg.experiments.drone)
        num_drones = self.cfg.experiments.num_drones
        self.position_ctrl = [DronePositionController(drone_model=drone) for _ in range(num_drones)]
        self.attitude_ctrl = [DroneAttitudeController(drone_model=drone) for _ in range(num_drones)]
        if self.verbose:
            print("[INFO] Controllers initialized.")

    def make_initial_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate initial positions and orientations for drones in a circle by default.
        """
        if self.verbose:
            print("[INFO] Making initial positions...")
        H = self.cfg.experiments.initial_height
        H_STEP = self.cfg.experiments.initial_height_step
        R = self.cfg.experiments.initial_radius
        num_drones = self.cfg.experiments.num_drones
        self.target_rpy = np.zeros(3)
        self.target_thrust = 0.0
        xyzs = np.array([
            [R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP]
            for i in range(num_drones)
        ])
        rpys = np.array([[0, 0, i * (np.pi/2)/num_drones] for i in range(num_drones)])
        if self.verbose:
            print(f"[INFO] xyzs: {xyzs}")
            print(f"[INFO] rpys: {rpys}")
        return xyzs, rpys

    def setup_waypoints(self):
        if self.verbose:
            print("[INFO] Setting up waypoints...")
        num_drones = self.cfg.experiments.num_drones
        control_freq_hz = self.cfg.experiments.control_freq_hz
        duration = self.cfg.experiments.duration_sec
        NUM_WP = int(control_freq_hz * duration + self.cfg.controller.prediction_horizon)
        TARGET_POS = []
        for j in range(num_drones):
            drone_target_pos = self.path_function.get_waypoints(NUM_WP, j, num_drones, self.cfg)

            # making sure that the initial positions of the reference and drone match
            init_pos_offset = self.INIT_XYZS - drone_target_pos[0, 0:3]
            drone_target_pos = drone_target_pos[:, 0:3] + init_pos_offset
            TARGET_POS.append(drone_target_pos)

        self.TARGET_POS = TARGET_POS
        self.wp_counters = np.zeros(num_drones, dtype=int)
        self.NUM_WP = NUM_WP
        if self.verbose:
            print(f"[INFO] Waypoint counters: {self.wp_counters}")
            print(f"[INFO] NUM_WP: {self.NUM_WP}")

    def setup_data_and_planner(self):
        """
        Loads dataset (if present). Do NOT instantiate planner here; experiments should create planners
        and pass self.run_logger into them.
        """
        if self.verbose:
            print("[INFO] Setting up data (planner creation is done by the experiment class).")
        self.data = self.find_compatible_processed_data(self.cfg.experiments.get("train_data", None))

        # No data available
        if self.verbose:
            print("[INFO] No data found.")
        self.initial_inputs = []
        self.initial_outputs = []

    def find_compatible_datasets(self):
        """Return a list of dataset names in data_dir that are compatible with this experiment config."""
        data_dir = Path(self.cfg.experiments.data_dir)
        candidates = [d for d in sorted(data_dir.iterdir()) if d.is_dir()]
        compatible = []
        for run_folder in candidates:
            cfg_file = run_folder / "run_config.yaml"
            if not cfg_file.exists():
                continue
            with open(cfg_file) as f:
                rcfg = yaml.safe_load(f)
            # Check frequency compatibility (add more criteria if needed)
            if (
                rcfg.get('experiments', {}).get('simulation_freq_hz') == self.cfg.experiments.simulation_freq_hz and
                rcfg.get('experiments', {}).get('control_freq_hz') == self.cfg.experiments.control_freq_hz
            ):
                compatible.append(run_folder.name)
        self.compatible_datasets = compatible
        return compatible

    def find_compatible_processed_data(self, train_data=None):
        """
        Searches for compatible preprocessed data. If a matching preprocessed file
        (preprocess YAML settings identical to current settings) is found,
        loads and returns it; otherwise processes from the best-matching raw data.
        'train_data' can be a specific dataset name; if None, use first compatible.
        """
        data_dir = Path(self.cfg.experiments.data_dir)
        # Use refactored dataset search!
        compatible_names = self.find_compatible_datasets()
        if not compatible_names:
            raise FileNotFoundError(f"No compatible datasets found in {data_dir}")

        # Find candidate directories
        if train_data:
            if train_data not in compatible_names:
                raise ValueError(f"Requested data_run '{train_data}' not in compatible datasets: {compatible_names}")
            candidate_dirs = [data_dir / train_data]
        else:
            candidate_dirs = [data_dir / name for name in compatible_names]

        wanted_preprocess = dict(getattr(self.cfg.controller, "preprocess", {}))   # loading other preprocess values
        # loading required preprocess values
        for k in ["normalization", "alignment", "control_affine"]:
            wanted_preprocess[k] = getattr(self.cfg.controller, k, False)
        wanted_preprocess["initialization_horizon"] = self.cfg.controller.initialization_horizon
        wanted_preprocess["prediction_horizon"] = self.cfg.controller.prediction_horizon
        wanted_preprocess["num_inputs"] = self.cfg.controller.num_inputs
        wanted_preprocess["num_outputs"] = self.cfg.controller.num_outputs

        best_match = None

        for run_folder in candidate_dirs:
            # Find all matching raw input npy files
            npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
            for cfile in npy_files:
                cfg_file = cfile.parent / "run_config.yaml"
                if not cfg_file.exists():
                    continue
                with open(cfg_file) as f:
                    rcfg = yaml.safe_load(f)
                # Extra compatibility check for safety
                if (
                    rcfg.get('experiments', {}).get('simulation_freq_hz') != self.cfg.experiments.simulation_freq_hz or
                    rcfg.get('experiments', {}).get('control_freq_hz') != self.cfg.experiments.control_freq_hz
                ):
                    continue

                # Search for ALL matching preprocessed versions
                processed_dir = cfile.parent / "preprocessed"
                matching_preprocessed = []
                if processed_dir.exists():
                    yaml_files = sorted(processed_dir.glob("*.yaml"))
                    for yfile in yaml_files:
                        npy_file = yfile.with_suffix('.npy')
                        if not npy_file.exists(): continue
                        with open(yfile) as pf:
                            pcfg = yaml.safe_load(pf)
                        actual_preprocess = pcfg.get('preprocessing', {})
                        keys_to_check = set(wanted_preprocess.keys()).union(set(actual_preprocess.keys()))
                        if all(wanted_preprocess.get(k) == actual_preprocess.get(k) for k in keys_to_check):
                            matching_preprocessed.append((npy_file, pcfg, yfile))

                if matching_preprocessed:
                    # Pick the most recent file
                    matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                    npy_file, pcfg, yfile = matching_preprocessed[0]
                    loaded = np.load(npy_file, allow_pickle=True)
                    if hasattr(loaded, "item"):
                        loaded = loaded.item()
                    return loaded

                # No matching preprocessing is found, but data matches
                if best_match is None:
                    best_match = cfile

        # No preprocessing results found, but matching data is found -> preprocess data is made
        if best_match:
            # Preprocess & save results for future reuse
            data = np.load(best_match)
            processed, preprocessing_log = preprocess_data(data, self.cfg, verbose=True)
            out_dir = Path(best_match).parent / "preprocessed"
            out_dir.mkdir(exist_ok=True)
            now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            data_file = out_dir / f"preprocessed_{now_str}.npy"
            yaml_file = out_dir / f"preprocessed_{now_str}.yaml"
            np.save(data_file, processed)
            with open(yaml_file, "w") as f:
                yaml.dump({"preprocessing": wanted_preprocess, "created": now_str}, f)
            return processed

        raise FileNotFoundError(f"No compatible data found in {data_dir}")

    # ------------------ Control Step Methods ------------------

    def step_control(self, i: int, obs: Any, action: np.ndarray):
        """
        Main control step template.
        Calls overridable hooks for pre, main, and post step logic.
        Subclasses should override these hooks, not this method.
        """
        for j in range(self.cfg.experiments.num_drones):

            self.pre_step_control(i, j, obs, action)
            if i % self.control_step_interval == 0:  # determine if it s a control step
                start_time = time.time()
                self.target_rpy, self.target_thrust = self.main_step_control(i, j, obs, action)
                dt = (time.time() - start_time)
                if getattr(self, "data_logger", None) is not None:
                    self.data_logger.stats_log({'[EXP] control_time': dt})
                self.post_step_control(i, j, obs, action)

                # increasing waypoint counter
                self.wp_counters[j] = self.wp_counters[j] + 1 if self.wp_counters[j] < (self.NUM_WP - 1) else 0
                print(self.wp_counters[j])

            # Now, always safe to call computeRPM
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
        """
        if self.verbose and i % 10 == 0:
            print(f"[INFO] Step {i}: log_step called. obs: {obs}")
        for j in range(self.cfg.experiments.num_drones):
            try:
                self.data_logger.log(
                    drone=j,
                    timestamp=i / self.env.CTRL_FREQ,
                    state=obs[j],
                    control=np.hstack(
                        [self.TARGET_POS[j][self.wp_counters[j]],  # ref pos xyz
                         np.zeros(3),  # ref velocity xyz
                         self.target_rpy,  # ref rpy
                         np.zeros(3)])  # ref velocity rpy
                )
            except Exception:
                # continue even if logging one drone fails
                self.log.exception("data_logger.log() failed", extra={"t": i, "drone": j})

    def render_step(self) -> None:
        """
        Render the simulation environment (if enabled).
        """
        if self.verbose:
            print("[INFO] Rendering environment...")
        try:
            self.env.render()
        except Exception:
            pass

    def sync_step(self, i: int, start_time: float) -> None:
        """
        Synchronize simulation step timing if GUI is enabled.
        """
        if self.cfg.experiments.gui:
            if self.verbose and i % 50 == 0:
                print(f"[INFO] Syncing step {i} at {time.time()-start_time:.3f}s")
            sync(i, start_time, self.env.CTRL_TIMESTEP)

    def end_experiment(self) -> None:
        """
        Clean up environment, save logs, and optionally plot results.
        Additional aggressive cleanup to avoid memory leaks across multirun in the same process.
        """
        if self.verbose:
            print("[INFO] Ending experiment. Saving logs and plotting if requested.")
        # Close env first (should free PyBullet client)
        try :
            self.env.close()
        except Exception:
            pass
        if self.cfg.experiments.save_flight:
            self.data_logger.save_as_csv(self.name) #save flight and data as csv
        else:
            self.data_logger.save_stats() #only save the resulting stats
        self.data_logger.close()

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