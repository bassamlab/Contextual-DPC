from copy import deepcopy

import logging
import numpy as np
from matplotlib import pyplot as plt, cm

from controller.base.dpc import DPC, dpc_data
from controller.base.select_dpc import SelectDPC
from controller.data_processing import (
    make_input_output_matrices,
    get_nparray_from_matrix,
    make_control_affine_input_output_matrices,
    normalize_data,
    normalize_affine_data,
    normalize_inputs,
    normalize_outputs,
    denormalize_inputs,
    denormalize_outputs,
)
from controller.drone.configs import DroneDPCConfig
from controller.drone.drone_data_processing import (
    align_drone_outputs,
    unalign_drone_outputs,
    align_drone_data,
    align_drone_inputs,
    unalign_drone_inputs,
)

logger = logging.getLogger(__name__)

class DroneDPC:
    def __init__(
        self,
        waypoints,
        data,
        config=DroneDPCConfig(),
    ):
        self.config = config
        self.waypoints = waypoints
        self.waypoint_counter = 0
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None

        if self.config.CONTROL_AFFINE:
            self.full_input_matrix, self.full_output_matrix = (
                make_control_affine_input_output_matrices(
                    data,
                    self.config.INITIALIZATION_HORIZON,
                    self.config.PREDICTION_HORIZON,
                    self.config.NUM_INPUTS,
                )
            )
            self.config.NUM_OUTPUTS = (
                self.config.NUM_OUTPUTS + self.config.NUM_INPUTS
            )
            self.config.Q_K = np.diag(
                np.concatenate(
                    (np.diag(self.config.Q_K), np.diag(self.config.R_K))
                )
            )
            self.config.Q_FK = np.diag(
                np.concatenate(
                    (np.diag(self.config.Q_FK), np.diag(self.config.R_K))
                )
            )
            self.config.R_K = self.config.R_DK
            self.config.R_DK = np.zeros_like(self.config.R_DK)
        else:
            self.full_input_matrix, self.full_output_matrix = (
                make_input_output_matrices(
                    data,
                    self.config.INITIALIZATION_HORIZON,
                    self.config.PREDICTION_HORIZON,
                    self.config.NUM_INPUTS,
                )
            )

        # DeePC Normalize initial positions to always be [0, 0]
        if config.ALIGNMENT:
            self.full_input_matrix, self.full_output_matrix = align_drone_data(
                self.full_input_matrix,
                self.full_output_matrix,
                config.INITIALIZATION_HORIZON,
                config.NUM_OUTPUTS,
            )
        if config.NORMALIZATION:
            if config.CONTROL_AFFINE:
                (
                    self.full_input_matrix,
                    self.full_output_matrix,
                    self.input_mean,
                    self.input_std,
                    self.output_mean,
                    self.output_std,
                ) = normalize_affine_data(
                    self.full_input_matrix,
                    self.full_output_matrix,
                    config.INITIALIZATION_HORIZON,
                    config.NUM_INPUTS,
                    config.NUM_OUTPUTS,
                )
            else:
                (
                    self.full_input_matrix,
                    self.full_output_matrix,
                    self.input_mean,
                    self.input_std,
                    self.output_mean,
                    self.output_std,
                ) = normalize_data(
                    self.full_input_matrix,
                    self.full_output_matrix,
                    config.INITIALIZATION_HORIZON,
                    config.NUM_INPUTS,
                    config.NUM_OUTPUTS,
                )

        data_matrix = dpc_data(self.full_input_matrix, self.full_output_matrix)

        match config.SAMPLING:
            case "select_dpc":
                self.dpc = SelectDPC(debug=False,
                                     data=data_matrix,
                                     config=config,
                                     constraint_callback=None,
                                     )
            case _:
                self.dpc = DPC(
                    debug=False,
                    data=data_matrix,
                    config=config,
                    constraint_callback=self.drone_constraints,
                )

    def plan(self, state, initial_inputs, initial_outputs, reference_trajectory=None):
        if reference_trajectory is None:
            reference_trajectory = self.calc_ref_traj(self.waypoints)
        self.ref_path = deepcopy(reference_trajectory)

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)
        if self.config.ALIGNMENT:
            u0 = initial_inputs[:, -1].copy()
            x0 = initial_outputs[:, -1].copy()

            initial_inputs = align_drone_inputs(initial_inputs, u0, x0)
            initial_outputs = align_drone_outputs(
                initial_outputs, u0, x0, self.config.NUM_OUTPUTS
            )
            reference_trajectory = align_drone_outputs(
                reference_trajectory, u0, x0, self.config.NUM_OUTPUTS
            )
        if self.config.NORMALIZATION:
            initial_inputs = normalize_inputs(
                initial_inputs,
                self.input_mean,
                self.input_std,
                self.config.NUM_INPUTS,
            )
            initial_outputs = normalize_outputs(
                initial_outputs,
                self.output_mean,
                self.output_std,
                self.config.NUM_OUTPUTS,
            )
            reference_trajectory = normalize_outputs(
                reference_trajectory,
                self.output_mean,
                self.output_std,
                self.config.NUM_OUTPUTS,
            )

        (
            inputs,
            outputs,
            diagnostics
        ) = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs
        )

        if self.config.DEBUG:
            self.debug_plot(
                reference_trajectory,
                initial_inputs,
                initial_outputs,
                inputs,
                outputs,
                self.config.NUM_OUTPUTS,
                diagnostics["output_matrix_past"],
                diagnostics["output_matrix_future"],
            )

        if self.config.NORMALIZATION:
            inputs = denormalize_inputs(
                inputs, self.input_mean, self.input_std, self.config.NUM_INPUTS
            )
            outputs = denormalize_outputs(
                outputs,
                self.output_mean,
                self.output_std,
                self.config.NUM_OUTPUTS,
            )
        if self.config.ALIGNMENT:
            inputs = unalign_drone_inputs(inputs, u0, x0)
            outputs = unalign_drone_outputs(
                outputs, u0, x0, self.config.NUM_OUTPUTS
            )

        if self.config.CONTROL_AFFINE:
            roll = get_nparray_from_matrix(outputs[3, :])
            pitch = get_nparray_from_matrix(outputs[4, :])
            yaw = get_nparray_from_matrix(outputs[5, :])
            thrust = get_nparray_from_matrix(outputs[6, :])
        else:
            roll = get_nparray_from_matrix(inputs[0, :])
            pitch = get_nparray_from_matrix(inputs[1, :])
            yaw = get_nparray_from_matrix(inputs[2, :])
            thrust = get_nparray_from_matrix(inputs[3, :])

        x = get_nparray_from_matrix(outputs[0, :])
        y = get_nparray_from_matrix(outputs[1, :])
        z = get_nparray_from_matrix(outputs[2, :])

        return roll, pitch, yaw, thrust, x, y, z, diagnostics

    def calc_ref_traj(
            self,
            reference_trajectory,           # Nx3 [[x,y,z], ...]ele

            *,
            ref_speed_mps: float = 0.5,           # target cruise speed (m/s)
            accel_mps2: float = 2.0,        # linear acceleration (m/s^2) from standstill
            closed: bool = True,
            step_scale: float = 1.0,        # multiply dt to control sampling stride
    ) -> np.ndarray:
        """
        Build a (NUM_OUTPUTS, T) reference by moving along the path with:
          - v(t) ramps linearly from 0 with accel_mps2 up to ref_speed_mps,
          - then cruises at ref_speed_mps.
        Sampling is based on the class's internal call counter (ignores drone state).

        Returns:
            np.ndarray with shape (self.config.NUM_OUTPUTS, T)
              rows 0..2 : x_ref, y_ref, z_ref
              rows 3..  : zeros
        """
        # --- Validate inputs & coerce path ---
        path = np.asarray(reference_trajectory, dtype=float)
        if path.ndim != 2 or path.shape[1] != 3:
            raise ValueError("reference_trajectory must be shape (N,3).")
        if path.shape[0] < 2:
            raise ValueError("Need at least 2 waypoints.")
        if ref_speed_mps <= 0:
            raise ValueError("ref_speed_mps must be > 0.")
        if accel_mps2 <= 0:
            # fall back to pure constant-speed behavior
            accel_mps2 = np.inf  # i.e., ramp ends instantly

        dt = float(self.config.DT)
        T  = int(self.config.PREDICTION_HORIZON)
        eps = 1e-12

        # --- Build segments (optionally close the loop) ---
        if closed:
            seg_starts = path
            seg_ends   = np.vstack([path[1:], path[0:1]])
        else:
            seg_starts = path[:-1]
            seg_ends   = path[1:]

        v_seg   = seg_ends - seg_starts
        seg_len = np.linalg.norm(v_seg, axis=1)
        keep    = seg_len > eps
        if not np.any(keep):
            raise ValueError("All path segments are zero length.")
        seg_starts, v_seg, seg_len = seg_starts[keep], v_seg[keep], seg_len[keep]

        nodes_s   = np.concatenate([[0.0], np.cumsum(seg_len)])
        total_len = nodes_s[-1]
        if total_len <= eps:
            raise ValueError("Total path length is zero.")

        # --- Reference kinematics: s(t) from standstill with linear ramp then cruise ---
        # Ramp duration
        t_ramp = ref_speed_mps / accel_mps2  # time to hit cruise speed

        # Piecewise-analytic arclength since reset:
        # s(t) = 0.5*a*t^2 for t <= t_ramp
        # s(t) = 0.5*a*t_ramp^2 + v_ref*(t - t_ramp) for t > t_ramp
        half_a_tr2 = 0.5 * accel_mps2 * t_ramp * t_ramp  # = 0.5 * v_ref^2 / a

        def s_of_t(t):
            t = np.asarray(t, dtype=float)
            before = t <= t_ramp
            s = np.empty_like(t, dtype=float)
            s[before]  = 0.5 * accel_mps2 * t[before] ** 2
            s[~before] = half_a_tr2 + ref_speed_mps * (t[~before] - t_ramp)
            return s

        # --- Times for current call ---
        dt_eff = dt * float(step_scale)
        t0 = self.ref_time_s  # elapsed "reference time" at start of this call

        k = np.arange(1, T + 1, dtype=float)
        t_samples = t0 + k * dt_eff  # future sample times within this horizon
        self.ref_time_s += dt_eff

        # Distance advanced across the horizon relative to t0
        s0_abs = s_of_t(t0)
        s_abs  = s_of_t(t_samples)
        ds     = s_abs - s0_abs  # (T,)

        wraps_this_call = 0
        if closed:
            loops_prev = int(np.floor(s0_abs / total_len))
            loops_now = int(np.floor(s_abs[0] / total_len))
            wraps_this_call = max(0, loops_now - loops_prev)

        self.total_loops = self.total_loops + wraps_this_call
        self.wraps_last_call = wraps_this_call

        # Starting arclength along the path at time t0
        if closed:
            s0_path = float(np.mod(s0_abs, total_len))
            s_targets = np.mod(s0_path + ds, total_len)
        else:
            s0_path = float(np.clip(s0_abs, 0.0, total_len - eps))
            s_targets = np.clip(s0_path + ds, 0.0, total_len - eps)

        # --- Interpolate polyline at s_targets ---
        idx = np.searchsorted(nodes_s, s_targets, side="right") - 1
        idx = np.clip(idx, 0, len(seg_len) - 1)
        s_local = np.minimum(s_targets - nodes_s[idx], seg_len[idx] - eps)
        tau = (s_local / seg_len[idx])[:, None]       # (T,1)
        pts = seg_starts[idx] + tau * v_seg[idx]      # (T,3)

        # --- Assemble (NUM_OUTPUTS, T) ---
        ref_out = np.zeros((self.config.NUM_OUTPUTS, T), dtype=float)
        ref_out[0, :], ref_out[1, :], ref_out[2, :] = pts[:, 0], pts[:, 1], pts[:, 2]

        # --- Advance the internal clock for the next call ---
        self.waypoint_counter += 1

        return ref_out

    def drone_constraints(
        self,
        initial_incremental_inputs,
        initial_extended_outputs,
        inputs,
        outputs,
    ):
        """
        Default constraints if no system-specific constraints function is passed.
        This can be as strict or relaxed as needed.
        """
        constraints = []

        return constraints

