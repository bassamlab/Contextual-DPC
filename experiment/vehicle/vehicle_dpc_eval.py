# experiment/vehicle/vehicle_dpc_eval.py
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from experiment.base_vehicle_experiment import BaseVehicleExperiment
from controller.vehicle_dpc.vehicle_dpc import VehicleDPC  # adjust path
from util.utils import nearest_point
from util.visualize import render_waypoints, render_local_plan, render_mpc_sol


class VehicleDPCEval(BaseVehicleExperiment):
    """
    Vehicle DPC evaluation:
      - warmup with default policy until initialization horizon is filled
      - then call VehicleDPC.plan(...) each control step
      - base step_control converts delta_des -> steerv (env expects steering velocity)
      - log_step builds the init buffers (inputs/outputs) at control rate (10 Hz)
    """

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        self.vehicle_dpc: Optional[VehicleDPC] = None

        # control-rate history (length = initialization_horizon)
        self._u_hist = None  # deque of shape (2,) : [accl, delta]
        self._y_hist = None  # deque of shape (4,) : [x, y, v, yaw]

        # reference trajectory (raceline): [x, y, yaw, speed]
        self._ref_x = None
        self._ref_y = None
        self._ref_yaw = None
        self._ref_speed = None
        self._ref_xy = None
        self._dlk = self.cfg.experiment.dlk  # average spacing

        self._ref_log = None # reference used for logging

    def setup_data_and_planner(self) -> None:
        super().setup_data_and_planner()
        if self.data is None:
            raise RuntimeError("VehicleDPCEval requires preprocessed data, but data is None.")

        # instantiate DPC
        self.vehicle_dpc = VehicleDPC(data=self.data, cfg=self.cfg, data_logger=self.data_logger)

        # horizons
        ctrl = self.cfg.controller
        init_h = int(getattr(ctrl, "initialization_horizon", getattr(ctrl, "init_horizon", 0)))
        if init_h <= 0:
            raise ValueError("controller.initialization_horizon must be > 0")
        self._u_hist = deque(maxlen=init_h)
        self._y_hist = deque(maxlen=init_h)

        # raceline reference arrays
        self._ref_x = np.asarray(self.track.raceline.xs, dtype=float)
        self._ref_y = np.asarray(self.track.raceline.ys, dtype=float)
        self._ref_yaw = np.asarray(self.track.raceline.yaws, dtype=float)
        self._ref_speed = np.asarray(self.track.raceline.vxs, dtype=float)

        self._ref_xy = np.stack([self._ref_x, self._ref_y], axis=1)

        # raceline -> waypoints expected by visualize.py
        self.vehicle_dpc.waypoints = list(zip(self.track.raceline.xs, self.track.raceline.ys))

        diffs = np.diff(self._ref_xy, axis=0)
        seglens = np.sqrt(np.sum(diffs * diffs, axis=1))
        #self._dlk = float(np.nanmean(seglens)) if seglens.size else 1.0

    # ------------------ DPC policy lives here ------------------

    def main_step_control(self, i: int, obs: Dict[str, Any]) -> Tuple[float, float]:
        """
        Return (delta_des, accl). Base step_control converts delta_des to steering velocity.

        Warmup:
          until we have init_h samples in both u_hist and y_hist -> return (0,0)
        """
        assert self.vehicle_dpc is not None
        assert self._u_hist is not None and self._y_hist is not None

        ctrl = self.cfg.controller
        init_h = int(getattr(ctrl, "initialization_horizon", getattr(ctrl, "init_horizon", 0)))
        pred_h = int(getattr(ctrl, "prediction_horizon", getattr(ctrl, "pred_horizon", 0)))
        if pred_h <= 0:
            raise ValueError("controller.prediction_horizon must be > 0")

        # reference trajectory for kinematic model: shape (4, pred_h+1) = [x;y;speed;yaw]
        ref = self._calc_ref_trajectory_kinematic_from_obs(obs, pred_h)
        self._ref_log = np.array([ref[0, 0], ref[1, 0], ref[2, 0], ref[3, 0]], dtype=float)
        #self.vehicle_dpc.ref_x = ref[0, :]
        #self.vehicle_dpc.ref_y = ref[1, :]

        # warmup until buffers are full
        if len(self._u_hist) < init_h or len(self._y_hist) < init_h:
            return 0.0, 0.0

        # build initial matrices (nu, init_h), (ny, init_h)
        U0 = np.stack(list(self._u_hist), axis=1)  # [accl, delta]
        Y0 = np.stack(list(self._y_hist), axis=1)  # [x, y, v, yaw]

        # ctrl_step in CONTROL ticks (10 Hz)
        ctrl_step = int(i // self.control_every_n_steps)
        sim_time = ctrl_step / float(self.cfg.experiment.control_freq_hz)

        accl_seq, delta_seq, pred_x, pred_y, *_ = self.vehicle_dpc.plan(
            initial_inputs=U0,
            initial_outputs=Y0,
            reference_trajectory=ref,
            ctrl_step=ctrl_step,
            sim_time=sim_time,
        )
        #self.vehicle_dpc.pred_x = pred_x
        #self.vehicle_dpc.pred_y = pred_y

        delta_des = float(np.asarray(delta_seq).reshape(-1)[0])
        accl_des = float(np.asarray(accl_seq).reshape(-1)[0])
        return accl_des, delta_des

    # ------------------ Buffer building happens here ------------------

    def log_step(self, i: int, obs: Dict[str, Any], action: np.ndarray, *, reference: np.ndarray | None = None) -> None:
        """
        Called at control rate by your base run loop.
        We use it to:
          1) keep existing CSV logging (super)
          2) append measured y_k and applied u_k (in DPC convention)
        """
        super().log_step(i, obs, action, reference=self._ref_log)

        # outputs y_k = [x, y, v, yaw]
        x = float(obs["pose_x"])
        y = float(obs["pose_y"])
        v = float(obs["linear_vel_x"])
        yaw = float(obs["pose_theta"])
        y_k = np.array([x, y, v, yaw], dtype=float)

        # inputs u_k should match dataset/controller: [accl, delta]
        agent = obs.get("agent_0", obs)
        delta_meas = float(agent.get("delta", 0.0))

        action_flat = np.asarray(action, dtype=float).reshape(-1)
        # base action ordering: [steerv, accl]
        accl_applied = float(action_flat[1])

        u_k = np.array([accl_applied, delta_meas], dtype=float)

        if self._u_hist is not None:
            self._u_hist.append(u_k)
        if self._y_hist is not None:
            self._y_hist.append(y_k)

    def register_render_callbacks(self) -> None:
        planner = self.vehicle_dpc  # what visualize.py expects

        self.simulation.add_render_callback(
            lambda scene, **kwargs: render_waypoints(planner, scene)
        )
        self.simulation.add_render_callback(
            lambda scene, **kwargs: render_local_plan(planner, scene)
        )
        self.simulation.add_render_callback(
            lambda scene, **kwargs: render_mpc_sol(planner, scene)
        )

    # ------------------ Reference generation ------------------

    def _calc_ref_trajectory_kinematic_from_obs(self, obs: Dict[str, Any], pred_h: int) -> np.ndarray:
        """
        Same logic as your calc_ref_trajectory_kinematic but uses obs dict (no State type).
        Output: (4, pred_h+1) with rows [x, y, speed, yaw]
        """
        agent = obs.get("agent_0", obs)
        x = float(agent.get("pose_x", obs.get("pose_x", 0.0)))
        y = float(agent.get("pose_y", obs.get("pose_y", 0.0)))
        v = float(agent.get("linear_vel_x", obs.get("linear_vel_x", 0.0)))

        # nearest point index on raceline
        _, _, _, ind = nearest_point(np.array([x, y]), self._ref_xy)

        ncourse = len(self._ref_x)

        # normalize yaw into [-pi, pi] (copy so we don't mutate raceline arrays)
        ref_yaw = self._ref_yaw.copy()
        ref_yaw[ref_yaw > np.pi] -= 2 * np.pi
        ref_yaw[ref_yaw < -np.pi] += 2 * np.pi

        dt_control = 1.0 / float(self.cfg.experiment.control_freq_hz)

        travel = abs(v) * dt_control * 2.0
        dind = travel / max(self._dlk, 1e-9)

        ind_list = int(ind) + np.insert(np.cumsum(np.repeat(dind, pred_h - 1)), 0, 0).astype(int)
        ind_list = np.mod(ind_list, ncourse)

        ref = np.zeros((4, pred_h), dtype=float)
        ref[0, :] = self._ref_x[ind_list]
        ref[1, :] = self._ref_y[ind_list]
        ref[2, :] = self._ref_speed[ind_list]
        ref[3, :] = ref_yaw[ind_list]
        return ref