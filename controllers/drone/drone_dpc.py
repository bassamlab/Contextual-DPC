from copy import deepcopy
from typing import Optional, Tuple

import numpy as np
from matplotlib import pyplot as plt, cm

from controllers.base.dpc import DPC, dpc_data
from controllers.data_processing import (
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
from controllers.drone.drone_data_processing import (
    align_drone_outputs,
    unalign_drone_outputs,
    align_drone_data,
    align_drone_inputs,
    unalign_drone_inputs,
)

#TODO implement data module and describe input and outputs of functions
class DroneDPC:
    """
    High-level Data-enabled Predictive Control (DeePC) wrapper for drone trajectory tracking.

    This class prepares input and output data, normalizes and aligns it, sets up DeePC,
    and provides methods to plan future drone trajectories.
    """

    def __init__(
        self,
        waypoints: np.ndarray,
        data: np.ndarray,
        config,
    ):
        self.config = config
        self.waypoints = waypoints
        self.waypoint_counter = 0
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None

        # Build input/output matrices, possibly for control-affine systems
        if self.config.CONTROL_AFFINE:
            self.full_input_matrix, self.full_output_matrix = make_control_affine_input_output_matrices(
                data,
                self.config.INITIALIZATION_HORIZON,
                self.config.PREDICTION_HORIZON,
                self.config.NUM_INPUTS,
            )
            # Expand outputs and cost matrices for control-affine
            self.config.NUM_OUTPUTS = (self.config.NUM_OUTPUTS + self.config.NUM_INPUTS)
            self.config.Q_K = np.diag(np.concatenate((np.diag(self.config.Q_K), np.diag(self.config.R_K))))
            self.config.Q_FK = np.diag(np.concatenate((np.diag(self.config.Q_FK), np.diag(self.config.R_K))))
            self.config.R_K = self.config.R_DK
            self.config.R_DK = np.zeros_like(self.config.R_DK)
        else:
            self.full_input_matrix, self.full_output_matrix = make_input_output_matrices(
                data,
                self.config.INITIALIZATION_HORIZON,
                self.config.PREDICTION_HORIZON,
                self.config.NUM_INPUTS,
            )

        # DeePC Normalize initial positions to always be [0, 0]
        if config.ALIGNMENT:
            self.full_input_matrix, self.full_output_matrix = align_drone_data(
                self.full_input_matrix,
                self.full_output_matrix,
                config.INITIALIZATION_HORIZON,
                config.NUM_OUTPUTS,
            )

        #matrice normalization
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

        self.dpc = DPC(
            debug=False,
            data=data_matrix,
            config=config,
            constraint_callback=self.drone_constraints,
        )

    def plan(
        self,
        state: np.ndarray,
        initial_inputs: np.ndarray,
        initial_outputs: np.ndarray,
        reference_trajectory: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Plan the next drone trajectory using DeePC.

        Args:
            state (np.ndarray): Current state of the drone (not used here).
            initial_inputs (np.ndarray): Past control input history (NUM_INPUTS x H_init).
            initial_outputs (np.ndarray): Past system output history (NUM_OUTPUTS x H_init).
            reference_trajectory (np.ndarray, optional): Explicit reference trajectory (NUM_OUTPUTS x T).

        Returns:
            Tuple of roll, pitch, yaw, thrust, x, y, z arrays for the prediction horizon.
        """
        # Prepare reference trajectory
        if reference_trajectory is None:
            reference_trajectory = self.calc_ref_traj(self.waypoints)
        self.ref_path = deepcopy(reference_trajectory)

        # Optionally align initial values and reference trajectory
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

        # Optionally normalize initial values and reference trajectory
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

        # Solve DeePC optimization problem
        (
            inputs,
            outputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
        ) = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs
        )

        # Optional debug visualiziation
        if self.config.DEBUG:
            self.debug_plot(
                reference_trajectory,
                initial_inputs,
                initial_outputs,
                inputs,
                outputs,
                self.config.NUM_OUTPUTS,
                output_matrix_past,
                output_matrix_future,
            )

        # Optionally denormalize and unalign final results
        if self.config.NORMALIZATION:
            inputs = denormalize_inputs(inputs, self.input_mean, self.input_std, self.config.NUM_INPUTS)
            outputs = denormalize_outputs(outputs, self.output_mean, self.output_std, self.config.NUM_OUTPUTS)
        if self.config.ALIGNMENT:
            inputs = unalign_drone_inputs(inputs, u0, x0)
            outputs = unalign_drone_outputs(outputs, u0, x0, self.config.NUM_OUTPUTS)

        # Unpack outputs and inputs for control-affine or direct mapping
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

        return roll, pitch, yaw, thrust, x, y, z

    def deques_to_padded_array(deques, pad_value=0.0):
        # Find the intended length (horizon) from non-empty deques, or set explicitly
        horizon = max((len(dq) for dq in deques), default=0)
        if horizon == 0:
            # fallback: use your config value, e.g., INITIALIZATION_HORIZON
            horizon = 3  # Set as needed

        # Pad each deque/list to the same length
        out = []
        for dq in deques:
            lst = list(dq)
            # Pad at the front (older values first) so newest values at the end
            if len(lst) < horizon:
                lst = ([pad_value] * (horizon - len(lst))) + lst
            out.append(lst)
        return np.array(out)

    def calc_ref_traj(
            self,
            reference_trajectory,           # Nx3 [[x,y,z], ...]
            *,
            ref_speed_mps: float = 0.25,           # target cruise speed (m/s)
            accel_mps2: float = 2.0,        # linear acceleration (m/s^2) from standstill
            closed: bool = True,
            step_scale: float = 1.0,        # multiply dt to control sampling stride
    ) -> np.ndarray:
        """
        Build reference trajectory by traversing waypoints at desired speed and acceleration.

        Args:
            reference_trajectory (np.ndarray): Nx3 array of waypoint coordinates.
            ref_speed_mps (float): Desired cruise speed (default 0.25 m/s).
            accel_mps2 (float): Desired acceleration (default 2.0 m/s^2).
            closed (bool): Whether to treat path as a closed loop.
            step_scale (float): Scale factor for time step sampling.

        Returns:
            np.ndarray: Reference trajectory with shape (NUM_OUTPUTS, T).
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

        dt = float(self.config.DTK)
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

    # def calc_ref_traj(
    #         self,
    #         obs: np.ndarray,
    #         reference_trajectory,  # Nx3 list/array: [[x,y,z], ...]
    #         *,
    #         ref_speed_mps: float = 0.2,  # constant reference speed (m/s)
    #         closed: bool = True,
    #         step_scale: float = 1.0,  # keeps your original "2.0" factor
    # ) -> np.ndarray:
    #     """
    #     Build a (7, T) reference with rows:
    #       0: x_ref, 1: y_ref, 2: z_ref, 3..6: zeros (inputs placeholder)
    #     Exactly T = self.config.PREDICTION_HORIZON columns.
    #
    #     Observation layout:
    #         pos = obs[0:3]      -> (x, y, z)
    #
    #     Args:
    #         obs: observation vector as above (only position used).
    #         reference_trajectory: Nx3 path [[x,y,z], ...]
    #         ref_speed_mps: constant reference speed (m/s) to space samples.
    #         closed: True -> treat path as loop; False -> end-clamped.
    #         step_scale: multiplier on DTK (default 2.0 to mirror prior logic).
    #
    #     Returns:
    #         np.ndarray with shape (7, T).
    #     """
    #     # --- unpack current position ---
    #     sx, sy, sz = map(float, obs[0:3])
    #     p0 = np.array([sx, sy, sz], dtype=float)
    #
    #     # --- coerce & validate path ---
    #     path = np.asarray(reference_trajectory, dtype=float)
    #     if path.ndim != 2 or path.shape[1] != 3:
    #         raise ValueError("reference_trajectory must be shape (N, 3) as [[x,y,z], ...].")
    #     N = path.shape[0]
    #     if N < 2:
    #         raise ValueError("Reference trajectory must have at least 2 points.")
    #
    #     DTK = float(self.config.DTK)
    #     T = int(self.config.PREDICTION_HORIZON)
    #
    #     if ref_speed_mps <= 0.0:
    #         raise ValueError("ref_speed_mps must be > 0.")
    #
    #     # --- build segment list (optionally add last->first for closed) ---
    #     if closed:
    #         seg_starts = path
    #         seg_ends = np.vstack([path[1:], path[0:1]])
    #     else:
    #         seg_starts = path[:-1]
    #         seg_ends = path[1:]
    #
    #     seg_vecs = seg_ends - seg_starts
    #     seg_len = np.linalg.norm(seg_vecs, axis=1)
    #
    #     # Handle zero-length segments (collapse them safely)
    #     eps = 1e-12
    #     valid = seg_len > eps
    #     if not np.all(valid):
    #         # Drop degenerate segments; if all degenerate, bail out
    #         seg_starts = seg_starts[valid]
    #         seg_ends = seg_ends[valid]
    #         seg_vecs = seg_vecs[valid]
    #         seg_len = seg_len[valid]
    #         if seg_len.size == 0:
    #             raise ValueError("All path segments have zero length.")
    #
    #     # Cumulative arclength at segment boundaries:
    #     # nodes_s has length = number_of_segments (+1 for open)
    #     nodes_s = np.concatenate([[0.0], np.cumsum(seg_len)])
    #     total_len = nodes_s[-1]
    #
    #     # --- project current position onto the polyline to get starting s ---
    #     # For each segment, compute projection parameter t in [0,1]
    #     # and distance to the projected point; pick the closest.
    #     # Vectorized computation:
    #     a = seg_starts  # (M,3)
    #     v = seg_vecs  # (M,3)
    #     w = p0 - a  # (M,3)
    #     vv = np.sum(v * v, axis=1)  # (M,)
    #     t = np.clip(np.sum(w * v, axis=1) / vv, 0.0, 1.0)
    #     proj = a + (t[:, None] * v)  # (M,3)
    #     d2 = np.sum((proj - p0) ** 2, axis=1)  # (M,)
    #     i_min = int(np.argmin(d2))
    #     s0 = float(nodes_s[i_min] + t[i_min] * seg_len[i_min])
    #
    #     # --- fixed spatial step from constant speed ---
    #     step = float(ref_speed_mps) * DTK * float(step_scale)
    #     if step < eps:
    #         step = eps
    #
    #     # Build the T target arclengths ahead of s0 (k = 1..T)
    #     k = np.arange(1, T + 1, dtype=float)
    #     s_targets = s0 + k * step
    #     if closed:
    #         s_targets = np.mod(s_targets, total_len)
    #     else:
    #         s_targets = np.clip(s_targets, 0.0, total_len - eps)
    #
    #     # --- interpolate points at s_targets along the polyline ---
    #     # For each s, find segment i with nodes_s[i] <= s < nodes_s[i+1]
    #     # Use searchsorted on nodes_s (ascending).
    #     idx = np.searchsorted(nodes_s, s_targets, side="right") - 1
    #     idx = np.clip(idx, 0, len(seg_len) - 1)
    #
    #     s_local = s_targets - nodes_s[idx]
    #     # guard against numerical > seg_len
    #     s_local = np.minimum(s_local, seg_len[idx] - eps)
    #
    #     tau = (s_local / seg_len[idx])[:, None]  # (T,1)
    #     pts = seg_starts[idx] + tau * seg_vecs[idx]  # (T,3)
    #
    #     # --- assemble (7, T): rows 0..2 = [x,y,z], rows 3..6 = zeros ---
    #     ref_out = np.zeros((7, T), dtype=float)
    #     ref_out[0, :] = pts[:, 0]
    #     ref_out[1, :] = pts[:, 1]
    #     ref_out[2, :] = pts[:, 2]
    #     return ref_out

    # def calc_ref_traj(
    #         self,
    #         obs: np.ndarray,
    #         reference_trajectory,  # Nx3 list/array: [[x,y,z], ...]
    #         *,
    #         closed: bool = True,
    # ) -> np.ndarray:
    #     # current target
    #     target_position = self.waypoints[self.waypoint_counter]
    #
    #     # check if reached
    #     pos = obs[0:3]
    #     tol = getattr(self.config, "WAYPOINT_TOL", 0.1)  # default tolerance 0.2 m
    #     if np.linalg.norm(pos - target_position) <= tol:
    #         if self.waypoint_counter < (len(self.waypoints) - 1):
    #             self.waypoint_counter += 1
    #         else:
    #             self.waypoint_counter = 0 if closed else len(self.waypoints) - 1
    #         target_position = self.waypoints[self.waypoint_counter]
    #
    #     # build constant reference trajectory
    #     reference_trajectory = np.zeros(
    #         [self.config.NUM_OUTPUTS, self.config.PREDICTION_HORIZON]
    #     )
    #     reference_trajectory[0, :] = target_position[0]
    #     reference_trajectory[1, :] = target_position[1]
    #     reference_trajectory[2, :] = target_position[2]
    #
    #     return reference_trajectory

    def drone_constraints(
        self,
        initial_incremental_inputs,
        initial_extended_outputs,
        inputs,
        outputs,
    ):
        """
        Default constraints for DeePC optimization (can be overridden for specific systems).

        Args:
            initial_incremental_inputs (np.ndarray): Initial incremental input sequence.
            initial_extended_outputs (np.ndarray): Initial output sequence (may include inputs).
            inputs (np.ndarray): Predicted incremental input sequence.
            outputs (np.ndarray): Predicted output sequence.

        Returns:
            list: List of CVXPY constraint objects.
        """
        constraints = []
        horizon = inputs.shape[1]
        num_inputs = inputs.shape[0]
        num_outputs = outputs.shape[0] - num_inputs

        if False and self.config.CONTROL_AFFINE:
            # Get last absolute input u₀
            last_u = initial_extended_outputs[
                -num_inputs:, -1
            ]  # shape (num_inputs,)

            # Loop through each input and time step
            for i in range(num_inputs):
                # Initialize running predicted absolute input
                predicted_u = last_u[i]
                for k in range(horizon):
                    predicted_u = (
                        predicted_u + inputs[i, k]
                    )  # recursively update uₖ = uₖ₋₁ + Δuₖ

                    # The predicted absolute input is in outputs[n_outputs + i, k]
                    output_u = outputs[num_outputs + i, k]

                    # Add constraint: output_u == predicted_u
                    constraints.append(output_u == predicted_u)

        return constraints

    def debug_plot(
        self,
        reference_trajectory,
        initial_inputs,
        initial_outputs,
        inputs,
        outputs,
        num_outputs,
        output_matrix_past=None,
        output_matrix_future=None,
    ):
        """
        Plots the reference point, initial and final output trajectories in 3D
        with color gradients
        to show direction. Also overlays past and future trajectory samples from the output matrix.

        output_matrix_past, output_matrix_future: (3*T, N), each column is [x1,y1,z1,x2,y2,z2,...]
        """
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        ref = np.array(reference_trajectory)
        ini = np.array(initial_outputs)
        out = np.array(outputs)

        T_ini = ini.shape[1]
        T_out = out.shape[1]

        # Create a combined colormap from blue to red
        cmap = cm.get_cmap("plasma", T_ini + T_out)
        colors_ini = cmap(np.linspace(0.0, 0.5, T_ini))
        colors_out = cmap(np.linspace(0.5, 1.0, T_out))

        # Plot initial output trajectory with gradient
        for i in range(T_ini - 1):
            ax.plot(
                ini[0, i: i + 2],
                ini[1, i: i + 2],
                ini[2, i: i + 2],
                color=colors_ini[i],
            )

        # Plot final output trajectory with gradient
        for i in range(T_out - 1):
            ax.plot(out[0, :], out[1, :], out[2, :], color=colors_out[i])

        # Plot reference as a single point
        goal = np.array([ref[0][0], ref[1][0], ref[2][0]])
        ax.scatter(
            goal[0],
            goal[1],
            goal[2],
            color="black",
            label="Reference Goal",
            s=50,
            marker="x",
        )

        # Plot output_matrix_past (gray lines)
        if output_matrix_past is not None:
            T_p = output_matrix_past.shape[0] // num_outputs
            for i in range(output_matrix_past.shape[1]):
                traj = output_matrix_past[:, i].reshape(T_p, num_outputs)
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    traj[:, 2],
                    color="gray",
                    alpha=0.3,
                    linewidth=0.8,
                )

        # Plot output_matrix_future (light blue lines)
        if output_matrix_future is not None:
            T_f = output_matrix_future.shape[0] // num_outputs
            for i in range(output_matrix_future.shape[1]):
                traj = output_matrix_future[:, i].reshape(T_f, num_outputs)
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    traj[:, 2],
                    color="skyblue",
                    alpha=0.3,
                    linewidth=0.8,
                )

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(
            "Trajectory with Direction, Reference, and Output Matrix Samples"
        )
        ax.legend()
        plt.tight_layout()
        plt.show()


