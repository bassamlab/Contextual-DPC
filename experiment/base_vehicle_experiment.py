import os
import time
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Tuple, Dict

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig

from util.config_logger import configure_logging
from controller.data_processing.loading import find_compatible_processed_data

from scenario.vehicle.sao_paolo import SaoPaolo
from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger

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
    data: Optional[np.ndarray]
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
        self.env = None
        self.track = None

        self.data_logger = None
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

        # planning cadence: plan_every_n_steps = control_freq / planner_freq
        control_freq_hz = float(getattr(self.cfg.experiment, "control_freq_hz", 100.0))
        planner_freq_hz = float(getattr(self.cfg.experiment, "planner_freq_hz", 10.0))
        self.plan_every_n_steps = max(1, int(round(control_freq_hz / planner_freq_hz)))

    # ------------------ Main loop ------------------

    def run(self) -> None:
        print("[BaseVehicleExperiment] Starting experiment run...")

        self.setup_logger()
        self.log.info("Setting up environment, controllers, data/planner...")
        self.setup_environment()
        self.setup_controllers()
        self.setup_data_and_planner()

        obs, info = self.env.reset(options={"poses": self.make_initial_pose()})
        environment_start_time = time.time()

        duration_sec = float(getattr(self.cfg.experiment, "duration_sec", 50.0))
        dt = float(getattr(self.cfg.experiment, "timestep", 0.01))
        final_i = int(duration_sec / dt)

        self.log.info(f"Entering main simulation loop: steps={final_i}, dt={dt}, plan_every={self.plan_every_n_steps}")

        for i in range(final_i):
            start_time = time.time()
            self.cli_update(start_time, i, final_i)

            action = self.step_control(i, obs)
            true_obs, reward, terminated, truncated, info = self.env.step(action)
            obs = deepcopy(true_obs)

            self.disturbance_step(i, obs, action)
            self.log_step(i, obs, action, reward, terminated, truncated, info)
            self.render_step()
            self.sync_step(i, environment_start_time, dt)

            self.data_logger.stats_log({"[EXP]_env_timestep": time.time() - start_time})

            if self._stop_due_to_crash:
                self.log.warning(
                    f"Stopping early due to crash detection at step {self._crash_step}, t={self._crash_time}"
                )
                break

            if bool(terminated) or bool(truncated):
                break

        self.end_experiment()
        self.log.info("Experiment finished")

    # ------------------ CLI Progress ------------------

    def cli_update(self, start_time: float, i: int, final_i: int) -> None:
        settings = self.cfg.get("progress_bar", {})
        if not settings.get("value", False):
            return

        min_period = float(settings.get("min_period_sec", 0.2))

        # Always print on first and last step
        if i != 0 and i != final_i - 1:
            if start_time < self.last_progress_time + min_period:
                return

        self.last_progress_time = start_time

        frac = i / max(1, final_i - 1)
        percent = frac * 100.0
        bar_width = int(settings.get("bar_width", 30))
        filled = int(round(bar_width * frac))
        bar = "█" * filled + "─" * (bar_width - filled)
        end = "\n" if i >= final_i - 1 else ""
        print(
            f"\rSimulation progress: |{bar}| {percent:6.2f}% ({i + 1}/{final_i})",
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
        track_name = getattr(self.cfg.experiment, "track", "SaoPaolo")
        if track_name == "SaoPaolo":
            self.track = SaoPaolo()
        else:
            raise RuntimeError(f"Unknown track '{track_name}'")

        render_mode = getattr(self.cfg.experiment, "render_mode", None)
        timestep = float(getattr(self.cfg.experiment, "timestep", 0.01))
        control_input = getattr(self.cfg.experiment, "control_input", "accl")

        self.env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={
                "map": self.track,
                "num_agents": 1,
                "control_input": control_input,
                "observation_config": {"type": "dynamic_state"},
                "timestep": timestep,
            },
            render_mode=render_mode,
        )
        # disable termination/truncation checks (data collection should not stop early)
        self.env.unwrapped._check_done = lambda: (False, [])

        # optional callbacks (keep same hook style as drone)
        self.register_render_callbacks()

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

        train_data = self.cfg.experiment.get("train_data", None)
        try:
            self.data, _meta = find_compatible_processed_data(self.cfg, train_data)
        except FileNotFoundError as e:
            # For robustness: allow running without data if explicitly requested
            if bool(getattr(self.cfg.experiment, "allow_no_data", False)):
                self.log.warning(f"No compatible data found, continuing because allow_no_data=true: {e}")
                self.data = None
            else:
                raise

    # ------------------ Initial pose ------------------

    def make_initial_pose(self) -> np.ndarray:
        """Pose format: [[x, y, yaw]]"""
        x0 = float(self.track.raceline.xs[0])
        y0 = float(self.track.raceline.ys[0])
        yaw0 = float(self.track.raceline.yaws[0])
        return np.array([[x0, y0, yaw0]], dtype=float)

    # ------------------ Control step ------------------

    def step_control(self, i: int, obs: Dict[str, Any]) -> np.ndarray:
        """
        Drone-like split into pre/main/post. Returns action array shape (1,2): [[steerv, accl]].
        """
        t0 = time.time()

        self.pre_step_control(i, obs)

        # plan only at planner cadence, hold last action otherwise (drone-like)
        if i % self.plan_every_n_steps == 0:
            steerpos, accl = self.main_step_control(i, obs)
            agent = obs.get("agent_0", obs)
            delta = float(agent.get("delta", 0.0))
            max_steerv = float(self.cfg.experiment.random_policy.max_steerv)
            dt_plan = self.plan_every_n_steps * float(getattr(self.cfg.experiment, "timestep", 0.01))
            steerv = np.clip((steerpos - delta) / dt_plan, -max_steerv, max_steerv)
            self._steerv, self._accl = float(steerv), float(accl)


        self.post_step_control(i, obs)

        self.data_logger.stats_log({"[EXP]_control_time": time.time() - t0})
        return np.array([[self._steerv, self._accl]], dtype=float)

    def pre_step_control(self, i: int, obs: Dict[str, Any]) -> None:
        pass

    def main_step_control(self, i: int, obs: Dict[str, Any]) -> Tuple[float, float]:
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

    def log_step(
        self,
        i: int,
        obs: Dict[str, Any],
        action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Dict[str, Any],
    ) -> None:
        """
        Default vehicle logging (single agent). Subclasses can override/add metrics.
        """
        agent = obs.get("agent_0", obs)

        self.data_logger.log(
            step=i,
            obs=agent,
            action=action.reshape(-1),  # [steerv, accl]
            reference=None,
            extra_data=None,  # optional: put per-step tracked stats here if you want
            timestep_s=float(getattr(self.cfg.experiment, "timestep", 0.01)),
        )

    def render_step(self) -> None:
        # Render iff the environment was created with a render_mode
        if getattr(self.env, "render_mode", None) is not None:
            try:
                self.env.render()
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
        try:
            if self.env is not None:
                self.env.close()
        except Exception:
            pass

        if bool(getattr(self.cfg.experiment, "save_flight", True)):
            self.data_logger.save_as_csv(f"{self.__class__.__name__}_traj")

        if bool(getattr(self.cfg.experiment, "save_stats", True)):
            self.data_logger.save_stats()

        if bool(getattr(self.cfg.experiment, "plot_trajectories", True)):
            self.data_logger.plot()

        try:
            self.data_logger.close()
        except Exception:
            pass

        try:
            plt.close("all")
        except Exception:
            pass

        print("Experiment ended.")