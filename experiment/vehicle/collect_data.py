from datetime import datetime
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
    vel_mean: float = 10.0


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
        self.data_rows = []  # list of lists
        self._start_wall = None

        self.delta_prev = 0.0

    # ------------------ control policy ------------------

    def main_step_control(self, i: int, obs: Dict[str, Any], ref = None) -> Tuple[float, float]:
        agent = obs.get("agent_0", obs)

        # how often we refresh the random "means"
        # i is env step; update means every (plan_every_n_steps * planner_steps_per_update) env steps
        if i % self.cfg.experiment.random_policy.update_every_n_steps == 0:
            lo, hi = self.cfg.experiment.random_policy.steer_mean_range
            self._rp.steer_mean = float(np.random.uniform(lo, hi))
            lo, hi = self.cfg.experiment.random_policy.vel_mean_range
            self._rp.vel_mean = float(np.random.uniform(lo, hi))

        steer_sigma = float(self.cfg.experiment.random_policy.steer_sigma)
        vel_sigma   = float(self.cfg.experiment.random_policy.vel_sigma)
        max_accl    = float(self.cfg.experiment.random_policy.max_accl)
        min_accl = float(self.cfg.experiment.random_policy.min_accl)
        max_steerv = float(getattr(self.cfg.experiment.random_policy, "max_steerv", 3.2))
        dt_ctrl = float(getattr(self.cfg.experiment, "timestep", 0.1))

        # sample desired steering position + desired speed
        steerpos_raw = float(np.random.normal(self._rp.steer_mean, steer_sigma))
        v_des    = float(np.random.normal(self._rp.vel_mean, vel_sigma))

        v_meas = float(agent.get("linear_vel_x", 0.0))

        # Clamp steering rate
        max_delta_change = max_steerv * dt_ctrl
        #delta_max = min(0.4189, (max(v_des, 1.0) / 9.07) ** (-1.0 / 0.369))
        delta_max = 0.4189
        steerpos = float(np.clip(steerpos_raw, self.delta_prev - max_delta_change, self.delta_prev + max_delta_change))
        steerpos = np.clip(steerpos, -delta_max, delta_max)
        self.delta_prev = steerpos

        # same logic as before:
        accl = np.clip((v_des - v_meas), min_accl, max_accl)

        return float(accl), float(steerpos)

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

    # ------------------ saving ------------------
    def end_experiment(self) -> None:
        # Keep this only if your vehicle base class needs cleanup
        super().end_experiment()

        folder = Path(self.output_folder)  # Use hydra run dir
        folder.mkdir(parents=True, exist_ok=True)
        base_filename = "inputs_outputs"
        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        csv_file = folder / f"{base_filename}_{now_str}.csv"
        npy_file = folder / f"{base_filename}_{now_str}.npy"
        array = self.data_logger.to_inputs_outputs_array()

        # Save to CSV with headers
        with open(csv_file, "w") as f:
            f.write(",".join(self.cfg.experiment.save_data_columns) + "\n")
            np.savetxt(f, array, delimiter=",")

        # Save fast npy
        # np.save(npy_file, array)
        print(f"Saved data to {csv_file} and {npy_file}.")

        self.data_logger.plot()
        self.data_logger.save_stats()