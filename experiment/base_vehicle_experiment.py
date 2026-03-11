import json
import os
import time
import logging
from copy import deepcopy
from pathlib import Path
from datetime import datetime
from typing import Any, Optional, Tuple, Dict, Union

import numpy as np
import matplotlib.pyplot as plt

from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig

from dataset.online_trajectory_updater import OnlineTrajectoryUpdater
from dataset.trajectory_dataset import TrajectoryDataset
from evaluation.evaluator import Evaluator
from experiment_logging.experiment_logger import ExperimentLogger
from util.config_logger import configure_logging

from scenario.vehicle.vehicle_scenario import VehicleScenario
from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger
from simulation.vehicle.factory import make_vehicle_simulation
from reference.vehicle.vehicle_reference_generator import VehicleReferenceGenerator

topic = "base_vehicle_exp"


class BaseVehicleExperiment:
    """
    Base class for vehicle experiments (single-agent F1TENTH).
    Mirrors the BaseDroneExperiment workflow as closely as possible:
    setup -> loop(step_control -> env.step -> log/render/sync) -> end_experiment.
    """

    cfg: DictConfig
    log: logging.Logger
    output_folder: Path

    env: Any
    track: Any

    data_logger: Optional[DataLogger]
    data: Optional[TrajectoryDataset]
    planner: Optional[Any]

    last_progress_time: float
    _stop_due_to_crash: bool
    _crash_time: Optional[float]
    _crash_step: Optional[int]
    crash_error_threshold: Optional[float]

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg

        hydra_cfg = HydraConfig.get()
        self.output_folder = Path(hydra_cfg.runtime.output_dir)
        mode = hydra_cfg.mode
        print(f"[BaseVehicleExperiment] Mode: {mode.name}  Run: {self.__class__.__name__}")
        print(f"[BaseVehicleExperiment] Output folder: {self.output_folder}")

        self.log = logging.getLogger(topic)
        self.track = None
        self.scenario = None
        self.simulation = None
        self.reference_generator = None
        self.online_trajectory_updater = None

        self.data_logger = None         # legacy
        self.experiment_logger = None   # new logger
        self.data = None
        self.planner = None

        # runtime state
        self.last_progress_time = -1.0
        self._stop_due_to_crash = False
        self._crash_time = None
        self._crash_step = None
        self.crash_error_threshold = getattr(self.cfg.experiment, "crash_error_threshold", None)

        # control bookkeeping
        self._steerv = 0.0
        self._accl = 0.0

        sim_freq_hz = float(getattr(self.cfg.experiment, "simulation_freq_hz", 100.0))
        control_freq_hz = float(getattr(self.cfg.experiment, "control_freq_hz", 10.0))
        log_freq_hz = float(getattr(self.cfg.experiment, "log_freq_hz", 10.0))

        self.control_every_n_steps = max(1, int(round(sim_freq_hz / control_freq_hz)))
        self.log_every_n_steps = max(1, int(round(sim_freq_hz / log_freq_hz)))


    # ------------------ Main loop ------------------

    def run(self) -> None:
        print("[BaseVehicleExperiment] Starting experiment run...")

        self.setup_logger()
        self.setup_environment()
        self.setup_controllers()
        self.setup_data_and_planner()
        self.register_render_callbacks()


        obs, info = self.simulation.reset(poses=self.scenario.get_initial_pose())
        obs_array = np.asarray((obs["pose_x"],obs["pose_x"],obs["linear_vel_x"],obs["pose_theta"]))
        environment_start_time = time.time()

        duration_sec = float(getattr(self.cfg.experiment, "duration_sec", 50.0))
        dt = float(getattr(self.cfg.experiment, "timestep", 0.1))
        final_i = int(duration_sec / dt)

        self.log_context()

        for i in range(final_i):
            start_time = time.time()

            # --- compute control ---
            ref, progress = self.reference_generator.get_reference(obs, self.cfg.controller.prediction_horizon)
            action = self.step_control(i, obs, ref)  # returns [[steerpos, accl]]
            self.cli_update(start_time, i, final_i, obs, ref)
            # else: hold last action
            agent_obs = obs.get("agent_0", obs)
            self.log_step(i, agent_obs, action, progress=progress)
            if self.cfg.dataset.online_trajectory_update.enabled:
                self.online_trajectory_updater.push_sample(action, obs_array)
                self.online_trajectory_updater.update(self.data)

            true_obs, reward, terminated, truncated, info = self.simulation.step(action)
            obs = deepcopy(true_obs)

            self.disturbance_step(i, obs, action)
            obs_array = np.asarray((obs["pose_x"], obs["pose_x"], obs["linear_vel_x"], obs["pose_theta"]))


            self.simulation.render()
            #self.sync_step(i, environment_start_time, dt)

            if self.data_logger is not None:
                self.data_logger.stats_log({"[EXP]_env_timestep": time.time() - start_time})

            if self._stop_due_to_crash:
                break
            if bool(terminated) or bool(truncated):
                break

        self.end_experiment()

    # ------------------ CLI Progress ------------------

    def cli_update(self, start_time: float, i: int, final_i: int, obs=None, ref=None) -> None:
        settings = self.cfg.get("progress_bar", {})
        if not settings.get("value", False):
            return

        min_period = float(settings.get("min_period_sec", 0.2))

        if i != 0 and i != final_i - 1:
            if start_time < self.last_progress_time + min_period:
                return

        self.last_progress_time = start_time

        frac = i / max(1, final_i - 1)
        percent = frac * 100.0
        bar_width = int(settings.get("bar_width", 30))
        filled = int(round(bar_width * frac))
        bar = "█" * filled + "─" * (bar_width - filled)

        speed_str = ""
        if obs is not None and ref is not None:
            v_actual = obs.get("linear_vel_x", 0.0)
            v_ref = float(ref[2, 0]) if ref.shape[0] > 2 else 0.0
            accl = self._accl
            steer = self._steerpos
            speed_str = f"  v={v_actual:.1f}/{v_ref:.1f} m/s  a={accl:.1f}  δ={steer:.3f}"

        end = "\n" if i >= final_i - 1 else ""
        print(
            f"\r|{bar}| {percent:5.1f}% ({i + 1}/{final_i}){speed_str}",
            end=end,
            flush=True,
        )


    # ------------------ Setup methods ------------------

    def setup_logger(self) -> None:
        os.makedirs(self.output_folder, exist_ok=True)

        logger_config = self.cfg.get("logger", {})
        log_root = logger_config.get("log_root", "logs")
        root_dir = Path(self.output_folder, log_root)
        console_level = logger_config.get("console_level", "INFO")
        topics = logger_config.get("topics", [topic])

        configure_logging(topics=topics, log_root=root_dir, level=console_level)
        self.log = logging.getLogger(topic)

        self.data_logger = DataLogger(
            logging_freq_hz=float(getattr(self.cfg.experiment, "control_freq_hz", 100.0)),
            output_folder=str(self.output_folder),
            duration_sec=float(getattr(self.cfg.experiment, "duration_sec", 50.0)),
            plot_yaw_arrows=bool(getattr(self.cfg.experiment, "plot_yaw_arrows", False)),
            yaw_arrow_stride=int(getattr(self.cfg.experiment, "yaw_arrow_stride", 25)),
            yaw_arrow_length=float(getattr(self.cfg.experiment, "yaw_arrow_length", 0.4)),
        )
        self.experiment_logger = ExperimentLogger()
        self.data_logger.add_tracked_stats(
            [
                "[EXP]_env_timestep",
                "[EXP]_control_time",
                "[EXP]_crash_time",
                "[EXP]_crash_step",
                "[EXP]_crash_metric",
            ]
        )

    def setup_environment(self) -> None:
        self.log.info("Setting up vehicle environment...")

        self.scenario = VehicleScenario.from_cfg(self.cfg)
        self.reference_generator = VehicleReferenceGenerator(self.cfg, self.scenario)

        self.simulation = make_vehicle_simulation(self.cfg)

    # optional callbacks (keep same hook style as drone)

    def register_render_callbacks(self) -> None:
        """Override in subclasses if you want to attach visual overlays."""
        pass

    def setup_controllers(self) -> None:
        """Vehicle experiments often don't have separate position/attitude controllers. Keep as hook."""
        self.log.info("setup_controllers(): no-op by default")

    def setup_data_and_planner(self) -> None:
        self.log.info("Loading compatible processed data (if configured)...")

        if not bool(getattr(self.cfg.experiment, "load_data", True)):
            self.log.info("load_data=false -> skipping dataset loading (smoke test mode).")
            self.data = None
            return

        try:
            self.data = TrajectoryDataset(self.cfg)
        except FileNotFoundError as e:
            # For robustness: allow running without data if explicitly requested
            if bool(getattr(self.cfg.experiment, "allow_no_data", False)):
                self.log.warning(f"No compatible data found, continuing because allow_no_data=true: {e}")
                self.data = None
            else:
                raise

        if self.cfg.dataset.online_trajectory_update.enabled:
            self.log.info("Loading online trajectory updater...")
            self.online_trajectory_updater = OnlineTrajectoryUpdater(self.cfg)

    # ------------------ Initial pose ------------------

    def make_initial_pose(self) -> np.ndarray:
        """Pose format: [[x, y, yaw]]"""
        x0 = float(self.track.raceline.xs[0])
        y0 = float(self.track.raceline.ys[0])
        yaw0 = float(self.track.raceline.yaws[0])
        return np.array([[x0, y0, yaw0]], dtype=float)

    # ------------------ Control step ------------------
    def step_control(self, i: int, obs: Dict[str, Any], ref) -> np.ndarray:
        """
        Drone-like split into pre/main/post. Returns action array shape (1,2): [[steerv, accl]].
        """
        t0 = time.time()

        self.pre_step_control(i, obs)

        # plan only at planner cadence, hold last action otherwise (drone-like)
        accl, steerpos = self.main_step_control(i, obs, ref)

        self._steerpos, self._accl = float(steerpos), float(accl)


        self.post_step_control(i, obs)

        self.data_logger.stats_log({"[EXP]_control_time": time.time() - t0})
        return np.array([[self._steerpos, self._accl]], dtype=float)

    def pre_step_control(self, i: int, obs: Dict[str, Any]) -> None:
        pass

    def main_step_control(self, i: int, obs: Dict[str, Any], ref) -> Tuple[float, float]:
        """
        Default: if a planner exists and has .plan(agent_obs), use it, else do nothing.
        """
        if self.planner is None:
            return 0.0, 0.0
        agent_obs = obs.get("agent_0", obs)
        out = self.planner.plan(agent_obs)
        if not (isinstance(out, tuple) and len(out) >= 2):
            raise RuntimeError("planner.plan(...) must return at least (steerv, accl)")
        return float(out[0]), float(out[1])

    def post_step_control(self, i: int, obs: Dict[str, Any]) -> None:
        pass

    def disturbance_step(self, i: int, obs: Dict[str, Any], action: np.ndarray) -> None:
        pass

    # ------------------ Logging / render / sync ------------------

    def log_step(self, i: int, obs: Dict[str, Any], action: np.ndarray, *, reference: Union[np.ndarray, None] = None, progress = None) -> None:
        """
        Log one vehicle timestep.
        """

        # --- timestamp ---
        control_step = i // self.control_every_n_steps
        timestamp_s = control_step / float(self.cfg.experiment.control_freq_hz)

        # --- state (from env observation dict) ---
        x = float(obs["pose_x"])
        y = float(obs["pose_y"])
        v = float(obs["linear_vel_x"])
        yaw = float(obs["pose_theta"])

        state = np.array([x, y, v, yaw], dtype=float)

        # --- control (commanded) ---
        action = np.asarray(action, dtype=float).reshape(-1)
        steerpos = float(action[0])
        accel = float(action[1])

        control = np.array([steerpos, accel], dtype=float)

        # --- log ---
        self.data_logger.log(
            agent_index=0,
            timestamp_s=timestamp_s,
            state=state,
            control=control,
            extra_data=None,
        )
        self.experiment_logger.log_experiment_step(
            t=timestamp_s,
            progress=progress,
            state=state,
            input=control,
            reference=reference,
            # optional: trajectory_weights=g, etc
        )

    def log_context(self):
        raceline = self.reference_generator.get_raceline()

        context = {
            "raceline": raceline,
        }

        self.experiment_logger.log_context(context)

    def render_step(self) -> None:
        # Render iff the environment was created with a render_mode
        if getattr(self.simulation.env, "render_mode", None) is not None:
            try:
                self.simulation.env.render()
            except Exception:
                pass

    def sync_step(self, i: int, start_wall: float, dt: float) -> None:
        """
        Drone base often syncs if GUI. For vehicles: optionally sleep to approximate real-time.
        """
        if not bool(getattr(self.cfg.experiment, "realtime", False)):
            return
        target = start_wall + (i + 1) * dt
        now = time.time()
        if target > now:
            time.sleep(target - now)

    def end_experiment(self) -> None:
        self.log.info("Ending experiment. Saving logs/plots if requested.")

        folder = Path(self.output_folder)
        folder.mkdir(parents=True, exist_ok=True)

        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        #filename_experiment_log = f"experiment_log_{now_str}"
        filename_experiment_log = f"experiment_log"
        filename_legacy_inputs_outputs = f"inputs_outputs_{now_str}"
        filename_results = f"results_{now_str}"

        context = {}

        # Try to get cost matrices from config
        q_k = OmegaConf.select(self.cfg, "controller.q_k")
        r_k = OmegaConf.select(self.cfg, "controller.r_k")
        r_dk = OmegaConf.select(self.cfg, "controller.r_dk")

        if q_k is not None or r_k is not None or r_dk is not None:
            context["cost"] = {}

            if q_k is not None:
                context["cost"]["q_k"] = np.asarray(q_k)
            if r_k is not None:
                context["cost"]["r_k"] = np.asarray(r_k)
            if r_dk is not None:
                context["cost"]["r_dk"] = np.asarray(r_dk)

        log = self.experiment_logger.finalize(context)  # whatever you call it
        log.save(folder / filename_experiment_log)
        log.save_legacy(folder / filename_legacy_inputs_outputs)

        if self.cfg.evaluation.enabled:
            evaluator = Evaluator(self.cfg.evaluation)
            results = evaluator.evaluate(log)
            with (folder / filename_results).open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, sort_keys=True)

        try:
            if self.simulation is not None:
                self.simulation.close()
        except Exception:
            pass

        try:
            self.data_logger.close()
        except Exception:
            pass

        try:
            plt.close("all")
        except Exception:
            pass

        print("Experiment ended.")