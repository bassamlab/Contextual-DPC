#!/usr/bin/env python3

import math
import os
from typing import List
from collections import deque

import numpy as np
from experiment_logging.experiment_logger import ExperimentLogger
import rclpy
from rclpy.node import Node
from omegaconf import DictConfig, OmegaConf
from hydra import compose, initialize_config_dir

from cpm_lab_dpc.srv import ComputeControlCommand

import experiment
from dataset.trajectory_dataset import TrajectoryDataset
from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger
from controller.vehicle_dpc.vehicle_dpc import VehicleDPC


def _same_size(a: List[float], b: List[float]) -> bool:
    return len(a) == len(b)


def _is_sorted_non_decreasing(a: List[float]) -> bool:
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def _hermite_interpolate(
    t_start: float,
    t_end: float,
    t_target: float,
    x_start: float,
    y_start: float,
    yaw_start: float,
    speed_start: float,
    x_end: float,
    y_end: float,
    yaw_end: float,
    speed_end: float,
) -> np.ndarray:
    delta_t = t_end - t_start
    if abs(delta_t) < 1e-9:
        return np.array([x_start, y_start, speed_start, yaw_start], dtype=float)

    tau = (t_target - t_start) / delta_t
    tau2 = tau * tau
    tau3 = tau2 * tau

    velocity_start_x = speed_start * math.cos(yaw_start) * delta_t
    velocity_start_y = speed_start * math.sin(yaw_start) * delta_t
    velocity_end_x = speed_end * math.cos(yaw_end) * delta_t
    velocity_end_y = speed_end * math.sin(yaw_end) * delta_t

    # Hermite spline coefficients
    p0 = 2 * tau3 - 3 * tau2 + 1
    m0 = tau3 - 2 * tau2 + tau
    p1 = -2 * tau3 + 3 * tau2
    m1 = tau3 - tau2

    x = x_start * p0 + velocity_start_x * m0 + x_end * p1 + velocity_end_x * m1
    y = y_start * p0 + velocity_start_y * m0 + y_end * p1 + velocity_end_y * m1

    # Hermite spline derivative coefficients
    dp0 = 6 * tau2 - 6 * tau
    dm0 = 3 * tau2 - 4 * tau + 1
    dp1 = -6 * tau2 + 6 * tau
    dm1 = 3 * tau2 - 2 * tau

    vx = (x_start * dp0 + velocity_start_x * dm0 + x_end * dp1 + velocity_end_x * dm1) / delta_t
    vy = (y_start * dp0 + velocity_start_y * dm0 + y_end * dp1 + velocity_end_y * dm1) / delta_t

    speed = math.hypot(vx, vy)
    yaw = math.atan2(vy, vx) if speed > 1e-9 else yaw_start

    return np.array([x, y, speed, yaw], dtype=float)


class DPCServiceNode(Node):
    def __init__(self, cfg: DictConfig):
        super().__init__("dpc_service_node", namespace="planner")

        self._cfg = cfg

        self._service_name = "compute_control_command"
        self._srv = self.create_service(
            ComputeControlCommand, self._service_name, self._handle
        )

        # Load dataset and initialize DPC
        self._data = TrajectoryDataset(self._cfg)
        output_dir = os.path.join(os.getcwd(), "outputs")
        self._data_logger = DataLogger(
            logging_freq_hz=float(getattr(self._cfg.experiment, "control_freq_hz", 100.0)),
            output_folder=str(output_dir),
            duration_sec=float(getattr(self._cfg.experiment, "duration_sec", 50.0)),
            plot_yaw_arrows=bool(getattr(self._cfg.experiment, "plot_yaw_arrows", False)),
            yaw_arrow_stride=int(getattr(self._cfg.experiment, "yaw_arrow_stride", 25)),
            yaw_arrow_length=float(getattr(self._cfg.experiment, "yaw_arrow_length", 0.4)),
        )
        self.dpc_logger = ExperimentLogger()
        self._dpc = VehicleDPC(data=self._data, cfg=self._cfg, data_logger=self.dpc_logger)

        # Initialize history buffers (like VehicleDPCEval)
        ctrl = self._cfg.controller
        self._init_h = int(getattr(ctrl, "initialization_horizon", getattr(ctrl, "init_horizon", 5)))
        self._pred_h = int(getattr(ctrl, "prediction_horizon", getattr(ctrl, "pred_horizon", 25)))

        # Control-rate history: [accl, delta] and [x, y, v, yaw]
        self._u_hist = deque(maxlen=self._init_h)  # inputs: [accl, delta]
        self._y_hist = deque(maxlen=self._init_h)  # outputs: [x, y, v, yaw]

        self._ctrl_step = 0  # Track control steps
        self._warmup_complete = False

        self.get_logger().info(
            f"DPCServiceNode up. Service: {self.get_namespace()}/{self._service_name}"
        )
        self.get_logger().info(
            f"Initialization horizon: {self._init_h}, Prediction horizon: {self._pred_h}"
        )

    def _advance_history(self, y_k: np.ndarray, accl: float = 0.0, delta: float = 0.0) -> None:
        self._y_hist.append(y_k)
        self._u_hist.append(np.array([float(accl), float(delta)], dtype=float))
        self._ctrl_step += 1

    def _handle(self, req: ComputeControlCommand.Request, res: ComputeControlCommand.Response):
        # Defaults (safe)
        res.success = False
        res.throttle = 0.0
        res.steering = 0.0

        # ---- basic input validation ----
        t = list(req.ref_time)
        rx = list(req.ref_x)
        ry = list(req.ref_y)
        ryaw = list(req.ref_yaw)
        rv = list(req.ref_speed)

        sizes_ok = (
                _same_size(t, rx) and _same_size(t, ry) and _same_size(t, ryaw) and _same_size(t, rv)
        )

        if (not sizes_ok) or (len(t) < 2):
            self.get_logger().warn(
                "ComputeControlCommand: invalid trajectory arrays "
                f"(need equal sizes and >=2 points). sizes: "
                f"t={len(t)} x={len(rx)} y={len(ry)} yaw={len(ryaw)} v={len(rv)}"
            )
            return res

        if not _is_sorted_non_decreasing(t):
            self.get_logger().warn("ComputeControlCommand: ref_time is not sorted. Rejecting request.")
            return res

        # Optional: basic sanity checks (avoid NaNs/Infs)
        if any((not math.isfinite(v)) for v in [req.now_sec, req.x, req.y, req.yaw, req.speed, req.battery_voltage]):
            self.get_logger().warn("ComputeControlCommand: request contains NaN/Inf in state scalars. Rejecting.")
            return res

        # ---- Build current state (outputs y_k) ----
        y_k = np.array([
            float(req.x),
            float(req.y),
            float(req.speed),
            float(req.yaw)
        ], dtype=float)

        # ---- Warmup phase ----
        if not self._warmup_complete:
            if len(self._y_hist) < self._init_h:
                default_accl = 0.0
                default_delta = 0.0

                self._y_hist.append(y_k)
                u_k = np.array([default_accl, default_delta], dtype=float)
                self._u_hist.append(u_k)

                res.success = True
                res.throttle = default_accl
                res.steering = default_delta

                self.get_logger().info(
                    f"Warmup: {len(self._y_hist)}/{self._init_h} samples collected"
                )

                return res
            else:
                self._warmup_complete = True
                self.get_logger().info("Warmup complete! DPC controller active.")

        # ---- Interpolate reference trajectory (like MPC does) ----
        try:
            # Build initial matrices from history
            U0 = np.stack(list(self._u_hist), axis=1)  # shape: (2, init_h)
            Y0 = np.stack(list(self._y_hist), axis=1)  # shape: (4, init_h)

            # Time parameters (match MPC timing/guardrails)
            dt_control_loop = 0.02
            dt_mpc = 0.05
            delay_comp_steps = 3
            t_now = float(req.now_sec)

            # MPC-style time window for reference interpolation
            t_start = t_now + delay_comp_steps * dt_control_loop + dt_mpc
            t_end = t_start + (self._pred_h - 1) * dt_mpc

            t_min = t[0]
            t_max = t[-1]

            if t_min >= t_start:
                self.get_logger().warn(
                    "Reference starts in the future (insufficient past context). Rejecting.",
                    throttle_duration_sec=1.0,
                )
                self._advance_history(y_k, accl=0.0, delta=0.0)
                return res

            if t_max < t_end:
                self.get_logger().warn(
                    "Reference does not cover full prediction horizon. Rejecting.",
                    throttle_duration_sec=1.0,
                )
                self._advance_history(y_k, accl=0.0, delta=0.0)
                return res

            # Interpolate reference at pred_h points into the future
            ref_x_interp = []
            ref_y_interp = []
            ref_v_interp = []
            ref_yaw_interp = []

            for i in range(self._pred_h):
                # Target time for this prediction step
                t_target = t_start + i * dt_mpc

                # Find the segment containing t_target
                start_idx = 0
                end_idx = 1

                for j in range(1, len(t)):
                    if t[j] >= t_target:
                        end_idx = j
                        start_idx = j - 1
                        break

                # Guard bounds (should be satisfied due to t_start/t_end checks)
                if t_target < t_min or t_target > t_max:
                    self.get_logger().warn(
                        f"Target time {t_target} outside reference window [{t_min}, {t_max}]. Rejecting.",
                        throttle_duration_sec=1.0,
                    )
                    self._advance_history(y_k, accl=0.0, delta=0.0)
                    return res

                # Linear interpolation between start and end
                t_start = t[start_idx]
                t_end = t[end_idx]

                if abs(t_end - t_start) < 1e-6:
                    t_end = t_start + 1e-6

                interp = _hermite_interpolate(
                    t_start=t_start,
                    t_end=t_end,
                    t_target=t_target,
                    x_start=rx[start_idx],
                    y_start=ry[start_idx],
                    yaw_start=ryaw[start_idx],
                    speed_start=rv[start_idx],
                    x_end=rx[end_idx],
                    y_end=ry[end_idx],
                    yaw_end=ryaw[end_idx],
                    speed_end=rv[end_idx],
                )

                ref_x_interp.append(float(interp[0]))
                ref_y_interp.append(float(interp[1]))
                ref_v_interp.append(float(interp[2]))
                ref_yaw_interp.append(float(interp[3]))

            # Build reference trajectory: shape (4, pred_h) = [x; y; speed; yaw]
            ref_traj = np.array([ref_x_interp, ref_y_interp, ref_v_interp, ref_yaw_interp], dtype=float)

            # Call DPC planner
            accl_seq, delta_seq, pred_x, pred_y, *_ = self._dpc.plan(
                initial_inputs=U0,
                initial_outputs=Y0,
                reference_trajectory=ref_traj,
                ctrl_step=self._ctrl_step,
                sim_time=t_now,
            )

            # Extract first control action
            accl = float(np.asarray(accl_seq).reshape(-1)[0])
            delta = float(np.asarray(delta_seq).reshape(-1)[0])

            # Update history
            self._advance_history(y_k, accl=accl, delta=delta)

        except Exception as e:
            self.get_logger().error(f"DPC plan() threw exception: {e}", throttle_duration_sec=1.0)
            import traceback
            self.get_logger().error(traceback.format_exc())
            self._advance_history(y_k, accl=0.0, delta=0.0)
            return res

        # Sanity check outputs
        if (not math.isfinite(accl)) or (not math.isfinite(delta)):
            self.get_logger().warn("DPC returned NaN/Inf. Returning zero command.")
            accl = 0.0
            delta = 0.0

        res.success = True
        res.throttle = accl
        res.steering = delta

        return res


def main():
    rclpy.init()

    import experiment
    config_dir = os.path.join(os.path.dirname(experiment.__file__), "config")

    data_dir = os.path.join(
        os.getcwd(), "src/high-level-controller/cpm_lab_dpc_core/data/vehicle")

    print(f"Loading Hydra config from: {config_dir}")
    print(f"Using data directory: {data_dir}")

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=cpm_lab",
                f"experiment.data_dir={data_dir}",
            ]
        )

    print(f"Loaded experiment: {cfg.experiment.get('_target_', 'unknown')}")

    node = DPCServiceNode(cfg)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass  # expected on Ctrl+C, don't let it propagate
    finally:
        log = node.dpc_logger.finalize(context=OmegaConf.to_container(cfg, resolve=True))
        log.save("dpc_run.npz")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
