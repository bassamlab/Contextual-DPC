# reference/vehicle_reference_generator.py
from __future__ import annotations

from typing import Any, Dict
import numpy as np

from dataset.data_processing.vehicle_data_processing import wrap_angle_pi
from util.utils import nearest_point


class VehicleReferenceGenerator:
    """
    Backend-agnostic reference generator based on a loaded scenario.
    Output: (4, pred_h) with rows [x, y, speed, yaw]
    """

    def __init__(self, cfg: Any, scenario: Any) -> None:
        self.cfg = cfg
        self.scenario = scenario

        # raceline reference arrays
        idx = self.scenario.raceline_col_idx

        self._progress = self.scenario.raceline_data[:, 0]
        self._ref_x = self.scenario.raceline_data[:, idx["x_m"]]
        self._ref_y = self.scenario.raceline_data[:, idx["y_m"]]
        self._ref_yaw = self.scenario.raceline_data[:, idx["psi_rad"]]
        self._ref_speed = self.scenario.raceline_data[:, idx["vx_mps"]]
        #self._ref_speed = np.clip(self._ref_speed, 0.0, 15)

        self._ref_xy = np.column_stack([self._ref_x, self._ref_y])

        # dlk from config
        self._dlk = float(self.cfg.experiment.dlk)

    def get_reference_(self, obs: Dict[str, Any], pred_h: int = 10) -> np.ndarray:
        agent = obs.get("agent_0", obs)

        x = float(agent.get("pose_x", obs.get("pose_x", 0.0)))
        y = float(agent.get("pose_y", obs.get("pose_y", 0.0)))
        v = float(agent.get("linear_vel_x", obs.get("linear_vel_x", 0.0)))

        if pred_h <= 0:
            return np.zeros((4, 0), dtype=float)

        # --- find nearest point on reference ---
        _, _, _, ind = nearest_point(np.array([x, y]), self._ref_xy)
        n = self._ref_x.shape[0]

        # --- arc-length step ---
        dt = 1.0 / float(self.cfg.experiment.control_freq_hz)
        ds = abs(v) * dt  # progress per step
        ds = max(ds, 1e-4)  # avoid stagnation

        # reference arc-length coordinate
        s0 = ind * self._dlk
        s_ref = s0 + ds * np.arange(pred_h)

        # wrap around track
        s_max = (n - 1) * self._dlk
        s_ref = np.mod(s_ref, s_max)

        # continuous index
        idx_float = s_ref / self._dlk
        idx0 = np.floor(idx_float).astype(int)
        idx1 = (idx0 + 1) % n
        w = idx_float - idx0

        # --- interpolate reference ---
        ref = np.zeros((4, pred_h), dtype=float)

        ref[0, :] = (1 - w) * self._ref_x[idx0] + w * self._ref_x[idx1]
        ref[1, :] = (1 - w) * self._ref_y[idx0] + w * self._ref_y[idx1]
        ref[2, :] = (1 - w) * self._ref_speed[idx0] + w * self._ref_speed[idx1]

        yaw0 = wrap_angle_pi(self._ref_yaw[idx0])
        yaw1 = wrap_angle_pi(self._ref_yaw[idx1])
        dyaw = wrap_angle_pi(yaw1 - yaw0)
        ref[3, :] = wrap_angle_pi(yaw0 + w * dyaw)

        return ref

    def get_reference(self, obs: Dict[str, Any], pred_h: int = 10) -> np.ndarray:
        agent = obs.get("agent_0", obs)

        x = float(agent.get("pose_x", obs.get("pose_x", 0.0)))
        y = float(agent.get("pose_y", obs.get("pose_y", 0.0)))
        v = float(agent.get("linear_vel_x", obs.get("linear_vel_x", 0.0)))

        _, _, _, ind = nearest_point(np.array([x, y]), self._ref_xy)
        ncourse = int(self._ref_x.shape[0])

        ref_yaw = wrap_angle_pi(self._ref_yaw.copy())

        dt_control = 1.0 / float(self.cfg.experiment.control_freq_hz)
        travel = abs(v) * dt_control #* 2.0
        dind = travel / max(self._dlk, 1e-9)

        if pred_h <= 0:
            return np.zeros((4, 0), dtype=float)

        if pred_h == 1:
            ind_list = np.array([int(ind)], dtype=int)
        else:
            ind_list = int(ind) + np.insert(
                np.cumsum(np.repeat(dind, pred_h+1)),
                0,
                0,
            ).astype(int)

        ind_list = np.mod(ind_list, ncourse)

        ref = np.zeros((4, pred_h), dtype=float)
        ref[0, :] = self._ref_x[ind_list[2:]]
        ref[1, :] = self._ref_y[ind_list[2:]]
        ref[2, :] = self._ref_speed[ind_list[2:]]
        ref[3, :] = ref_yaw[ind_list[2:]]

        progress = self._progress[ind_list[0]]

        return ref, progress

    def get_raceline(self):
        return [self._progress, self._ref_x, self._ref_y, self._ref_speed, self._ref_yaw]

