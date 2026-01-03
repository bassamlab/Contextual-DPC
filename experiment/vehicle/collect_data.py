import os
import time
import yaml
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
from typing import Any, Dict, Tuple, Optional

from experiment.base_vehicle_experiment import BaseVehicleExperiment


@dataclass
class RandomPolicyState:
    steer_mean: float = 0.0
    vel_mean: float = 6.0


class VehicleCollectData(BaseVehicleExperiment):
    """
    Collects (u,y) samples similar to the old script, but inside the BaseVehicleExperiment pipeline.

    We log every log_every_n_steps:
      inputs: [accl, delta]
      outputs: [pose_x, pose_y, linear_vel_x, pose_theta_wrapped]
    and save a numpy array of shape (N, 6).
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._rp = RandomPolicyState()
        self._dataset_rows = []  # list of lists
        self._start_wall = None

    # ------------------ control policy ------------------

    def main_step_control(self, i: int, obs: Dict[str, Any]) -> Tuple[float, float]:
        agent = obs.get("agent_0", obs)

        # how often we refresh the random "means"
        planner_steps_per_update = int(getattr(self.cfg.experiment.random_policy, "update_every_n_planner_steps", 10))
        # i is env step; update means every (plan_every_n_steps * planner_steps_per_update) env steps
        update_every_env_steps = self.plan_every_n_steps * planner_steps_per_update

        if i % update_every_env_steps == 0:
            lo, hi = self.cfg.experiment.random_policy.steer_mean_range
            self._rp.steer_mean = float(np.random.uniform(lo, hi))
            lo, hi = self.cfg.experiment.random_policy.vel_mean_range
            self._rp.vel_mean = float(np.random.uniform(lo, hi))

        steer_sigma = float(self.cfg.experiment.random_policy.steer_sigma)
        vel_sigma   = float(self.cfg.experiment.random_policy.vel_sigma)
        max_accl    = float(self.cfg.experiment.random_policy.max_accl)
        max_steerv  = float(self.cfg.experiment.random_policy.max_steerv)

        # sample desired steering position + desired speed
        steerpos = float(np.random.normal(self._rp.steer_mean, steer_sigma))
        v_des    = float(np.random.normal(self._rp.vel_mean, vel_sigma))

        v_meas = float(agent.get("linear_vel_x", 0.0))
        delta  = float(agent.get("delta", 0.0))

        # same logic as before:
        accl = np.clip(v_des - v_meas, -max_accl, max_accl)
        # steering speed to reach steerpos in 0.1s (planner period)
        dt_plan = self.plan_every_n_steps * float(getattr(self.cfg.experiment, "timestep", 0.01))
        if dt_plan <= 0:
            dt_plan = 0.1

        return float(steerpos), float(accl)

    # ------------------ disturbance / noise ------------------

    def disturbance_step(self, i: int, obs: Dict[str, Any], action: np.ndarray) -> None:
        # apply measurement noise by modifying obs AFTER env.step, like old script
        if not bool(getattr(self.cfg.experiment, "measurement_noise", False)):
            return

        agent = obs.get("agent_0", None)
        if agent is None:
            return

        ns = getattr(self.cfg.experiment, "noise", {})
        p_std = float(getattr(ns, "position_std", 0.05))
        v_std = float(getattr(ns, "velocity_std", 0.05))
        h_std = float(getattr(ns, "heading_std", 0.01))

        agent["pose_x"] = float(agent.get("pose_x", 0.0) + np.random.normal(0.0, p_std))
        agent["pose_y"] = float(agent.get("pose_y", 0.0) + np.random.normal(0.0, p_std))
        agent["linear_vel_x"] = float(agent.get("linear_vel_x", 0.0) + np.random.normal(0.0, v_std))
        agent["pose_theta"] = float(agent.get("pose_theta", 0.0) + np.random.normal(0.0, h_std))

    # ------------------ dataset logging ------------------

    @staticmethod
    def _wrap_pi(theta: float) -> float:
        # map to [-pi, pi]
        return float((theta + np.pi) % (2 * np.pi) - np.pi)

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
        super().log_step(i, obs, action, reward, terminated, truncated, info)

        log_every = int(getattr(self.cfg.experiment, "log_every_n_steps", 10))
        if i % log_every != 0:
            return

        agent = obs.get("agent_0", obs)

        # dataset input uses [accl, delta] like old script
        accl  = float(action.reshape(-1)[1])
        delta = float(agent.get("delta", np.nan))

        x = float(agent.get("pose_x", np.nan))
        y = float(agent.get("pose_y", np.nan))
        v = float(agent.get("linear_vel_x", np.nan))
        yaw = self._wrap_pi(float(agent.get("pose_theta", np.nan)))

        self._dataset_rows.append([accl, delta, x, y, v, yaw])

    # ------------------ saving ------------------

    def end_experiment(self) -> None:
        # first run base end (env close, logger save/plot)
        super().end_experiment()

        # now save dataset
        dataset_root = Path(getattr(self.cfg.experiment, "dataset_root", "data/vehicle/new_data"))
        dataset_root.mkdir(parents=True, exist_ok=True)

        ts = time.strftime("%Y-%m-%dT%H-%M-%S")
        arr = np.asarray(self._dataset_rows, dtype=float)

        npy_path = dataset_root / f"inputs_outputs_{ts}.npy"
        np.save(npy_path, arr)

        # save run config so your loader can validate compatibility
        run_cfg = {
            "domain": "vehicle",
            "timestep": float(getattr(self.cfg.experiment, "timestep", 0.01)),
            "control_freq_hz": float(getattr(self.cfg.experiment, "control_freq_hz", 100.0)),
            "planner_freq_hz": float(getattr(self.cfg.experiment, "planner_freq_hz", 10.0)),
            "log_every_n_steps": int(getattr(self.cfg.experiment, "log_every_n_steps", 10)),
        }
        with open(dataset_root / "run_config.yaml", "w") as f:
            yaml.safe_dump(run_cfg, f)

        print(f"[VehicleCollectData] Saved dataset: {npy_path}  shape={arr.shape}")