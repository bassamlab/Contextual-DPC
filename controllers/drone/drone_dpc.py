import logging
from experiments.custom_logger import CustomLogger as DataLogger
from copy import deepcopy
from typing import Optional, Tuple

import os
import numpy as np
from controllers.base.dpc import DPC, DPCdata, DPCWeights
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

from matplotlib import cm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt


class DroneDPC:
    def __init__(self, data: np.ndarray, cfg,
                 logger: Optional[logging.Logger] = None,
                 data_logger: Optional[DataLogger] = None
                 ):
        self.cfg = cfg
        self.ctrl = self.cfg.controller
        self.logger = logger or logging.getLogger(__name__)
        self.data_logger = data_logger
        self.data_logger.add_tracked_stat('[DroneDPC] solver_result') #adding tracking variables to datalogger
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None
        self.debug_drone = self.ctrl.debug
        # Build data matrices (same as before)...
        if self.ctrl.control_affine:
            self.output_dim = self.ctrl.num_outputs + self.ctrl.num_inputs
            self.full_input_matrix, self.full_output_matrix = make_control_affine_input_output_matrices(
                data,
                self.ctrl.initialization_horizon,
                self.ctrl.prediction_horizon,
                self.ctrl.num_inputs,
            )
            self.q_k = np.diag(np.concatenate((np.diag(np.array(self.ctrl.q_k)), np.diag(np.array(self.ctrl.r_k)))))
            self.q_fk = np.diag(np.concatenate((np.diag(np.array(self.ctrl.q_fk)), np.diag(np.array(self.ctrl.r_k)))))
            self.r_k = np.array(self.ctrl.r_dk)
            self.r_dk = np.zeros_like(self.ctrl.r_dk)
        else:
            self.full_input_matrix, self.full_output_matrix = make_input_output_matrices(
                data,
                self.ctrl.initialization_horizon,
                self.ctrl.prediction_horizon,
                self.ctrl.num_inputs,
            )
            self.output_dim = self.ctrl.num_outputs
            self.q_k = np.array(self.ctrl.q_k)
            self.q_fk = np.array(self.ctrl.q_fk)
            self.r_k = np.array(self.ctrl.r_k)
            self.r_dk = np.array(self.ctrl.r_dk)

        self.logger.debug("Built full input/output matrices", extra={
            "full_input_matrix_shape": getattr(self.full_input_matrix, "shape", None),
            "full_output_matrix_shape": getattr(self.full_output_matrix, "shape", None),
            "output_dim": self.output_dim,
        })

        if self.ctrl.alignment:
            self.full_input_matrix, self.full_output_matrix = align_drone_data(
                self.full_input_matrix,
                self.full_output_matrix,
                self.ctrl.initialization_horizon,
                self.output_dim,
            )
            self.logger.debug("Applied alignment to data matrices")

        if self.ctrl.normalization:
            if self.ctrl.control_affine:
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
                    self.ctrl.initialization_horizon,
                    self.ctrl.num_inputs,
                    self.output_dim,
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
                    self.ctrl.initialization_horizon,
                    self.ctrl.num_inputs,
                    self.output_dim,
                )
            self.logger.debug("Applied normalization to data matrices", extra={
                "input_mean_shape": getattr(getattr(self, "input_mean", None), "shape", None),
                "output_mean_shape": getattr(getattr(self, "output_mean", None), "shape", None),
            })

        data_matrix = DPCdata(self.full_input_matrix, self.full_output_matrix)
        self.dpc_weights = DPCWeights(
            q_k=self.q_k,
            q_fk=self.q_fk,
            r_k=self.r_k,
            r_dk=self.r_dk,
        )

        # Pass the logger into the DPC implementation so it logs to the run-scoped file
        self.dpc = DPC(
            data=data_matrix,
            config=self.cfg,
            output_dim=self.output_dim,
            weights=self.dpc_weights,
            constraint_callback=self.drone_constraints,
            debug=self.ctrl.debug,
            logger=self.logger,
            data_logger=self.data_logger,
        )
        self.logger.debug("DroneDPC created and DPC instance initialized")

    @staticmethod
    def pad_reference_trajectory(reference_trajectory: np.ndarray, num_outputs: int) -> np.ndarray:
        T = reference_trajectory.shape[1]
        if reference_trajectory.shape[0] > num_outputs:
            raise ValueError(f"Reference trajectory has too many rows: {reference_trajectory.shape[0]} > {num_outputs}")
        if reference_trajectory.shape[0] < num_outputs:
            pad = np.zeros((num_outputs - reference_trajectory.shape[0], T))
            reference_trajectory = np.vstack([reference_trajectory, pad])
        return reference_trajectory

    def plan(
        self,
        initial_inputs: np.ndarray,
        initial_outputs: np.ndarray,
        reference_trajectory: np.ndarray,
        sim_step: Optional[int] = None,
        sim_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Added optional sim_step and sim_time which will be forwarded to DPC.solve_dpc_problem and included in logs.
        """
        DroneDPC_plan_log = {} #creating empty log for data_logger()
        reference_trajectory = self.pad_reference_trajectory(reference_trajectory, self.output_dim)
        self.ref_path = deepcopy(reference_trajectory)

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)
        self.logger.debug("Plan called", extra={
            "initial_inputs_shape": getattr(initial_inputs, "shape", None),
            "initial_outputs_shape": getattr(initial_outputs, "shape", None),
            "reference_shape": getattr(reference_trajectory, "shape", None),
            "sim_step": sim_step, "sim_time": sim_time,
        })

        if self.ctrl.alignment:
            u0 = initial_inputs[:, -1].copy()
            x0 = initial_outputs[:, -1].copy()
            initial_inputs = align_drone_inputs(initial_inputs, u0, x0)
            initial_outputs = align_drone_outputs(initial_outputs, u0, x0, self.output_dim)
            reference_trajectory = align_drone_outputs(reference_trajectory, u0, x0, self.output_dim)
            self.logger.debug("Aligned initial inputs/outputs/reference", extra={"u0_shape": getattr(u0, "shape", None), "x0_shape": getattr(x0, "shape", None)})

        if self.ctrl.normalization:
            initial_inputs = normalize_inputs(initial_inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            initial_outputs = normalize_outputs(initial_outputs, self.output_mean, self.output_std, self.output_dim)
            reference_trajectory = normalize_outputs(reference_trajectory, self.output_mean, self.output_std, self.output_dim)
            self.logger.debug("Normalized initial inputs/outputs/reference")

        # call solver (DPC) and forward sim metadata
        self.logger.debug(
            "Calling DPC.solve_dpc_problem",
            extra={"reference_shape": getattr(reference_trajectory, "shape", None), "sim_step": sim_step,
                   "sim_time": sim_time},)

        # Call the solver directly and let unexpected exceptions propagate so real bugs aren't swallowed.
        result = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs, sim_step=sim_step, sim_time=sim_time
        )

        # Handle solver signalling failure via None (or tuple containing None) with a fallback.
        if result is None or (isinstance(result, tuple) and any(r is None for r in result)):
            msg = "DPC solver returned None (failed to find a solution). Using fallback: repeat last known input/output over the horizon."
            if getattr(self.ctrl, "debug", False):
                self.logger.warning(msg, extra={"sim_step": sim_step, "sim_time": sim_time})
            horizon = getattr(self.ctrl, "prediction_horizon", initial_inputs.shape[1])
            last_u = initial_inputs[:, -1]
            last_y = initial_outputs[:, -1]
            inputs = np.tile(last_u.reshape(-1, 1), (1, horizon))
            outputs = np.tile(last_y.reshape(-1, 1), (1, horizon))
            trajectory_weights = np.zeros((self.output_dim, horizon))
            output_matrix_past = None
            output_matrix_future = None
            self.logger.debug(
                "Fallback generated",
                extra={"horizon": horizon, "last_u": last_u.tolist() if hasattr(last_u, "tolist") else None,
                       "sim_step": sim_step},
            )
        else:
            (inputs, outputs, trajectory_weights, output_matrix_past, output_matrix_future) = result

        #debug plot
        if self.debug_drone:
            try:
                # forward sim metadata to plotting for filename and logging
                self.debug_plot(reference_trajectory, initial_inputs, initial_outputs,
                                inputs, outputs, self.output_dim, output_matrix_past, output_matrix_future,
                                sim_step=sim_step, sim_time=sim_time)
            except Exception:
                self.logger.exception("debug_plot raised an exception; continuing without plot")

        #input, output handling based on settings
        #todo notably we do not denormalize self, figure out if this affects the result
        if self.ctrl.normalization:
            inputs = denormalize_inputs(inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            outputs = denormalize_outputs(outputs, self.output_mean, self.output_std, self.output_dim)
        if self.ctrl.alignment:
            inputs = unalign_drone_inputs(inputs, u0, x0)
            outputs = unalign_drone_outputs(outputs, u0, x0, self.output_dim)
        if self.ctrl.control_affine:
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

        try:
            self.logger.info("Planner returned prediction heads", extra={
                "roll_head": roll[:5].tolist() if hasattr(roll, "__len__") else None,
                "pitch_head": pitch[:5].tolist() if hasattr(pitch, "__len__") else None,
                "yaw_head": yaw[:5].tolist() if hasattr(yaw, "__len__") else None,
                "sim_step": sim_step,
                "sim_time": sim_time,
            })
        except Exception:
            self.logger.exception("Failed to log prediction head")

        self.data_logger.stats_log(DroneDPC_plan_log) #saving the logged results
        return roll, pitch, yaw, thrust, x, y, z

    def deques_to_padded_array(deques, pad_value=0.0):
        horizon = max((len(dq) for dq in deques), default=0)
        if horizon == 0:
            horizon = 3
        out = []
        for dq in deques:
            lst = list(dq)
            if len(lst) < horizon:
                lst = ([pad_value] * (horizon - len(lst))) + lst
            out.append(lst)
        return np.array(out)

    def drone_constraints(self, initial_incremental_inputs, initial_extended_outputs, inputs, outputs):
        constraints = []
        horizon = inputs.shape[1]
        num_inputs = inputs.shape[0]
        num_outputs = outputs.shape[0] - num_inputs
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
            max_point_labels=20,
            annotate_points=True,
            sim_step: Optional[int] = None,
            sim_time: Optional[float] = None,
    ):
        """
        Improved debug plotting helper for 3D trajectories.

        Notes:
        - Use only the first 3 rows of outputs/initial_outputs for X/Y/Z plotting.
        - Fallback to a 2D plot if fewer than 3 rows are present.
        - Guards when plotting sample matrices so we only index available columns.
        - Saves the plot to self.data_logger.OUTPUT_FOLDER/trajectory_debug with sim_step (or sim_time) in filename.
        - Ensures the initial (past) trajectory plotted has the same length as past sample trajectories by right-aligning the initial outputs if necessary.
        """
        try:
            # Convert to arrays
            ref = np.array(reference_trajectory)
            ini = np.array(initial_outputs)
            out = np.array(outputs)

            # Basic dims
            T_ini = ini.shape[1] if ini.ndim == 2 else 0
            T_out = out.shape[1] if out.ndim == 2 else 0

            # If we have output_matrix_past, compute its implicit past length (T_p).
            T_p = None
            if output_matrix_past is not None and num_outputs > 0:
                try:
                    T_p = int(output_matrix_past.shape[0] // num_outputs)
                except Exception:
                    T_p = None

            # Right-align initial_outputs into a padded array of length T_p when needed.
            # We pad on the left by repeating the earliest available column so the most recent
            # initial output aligns with the last column of the past-sample horizon.
            if T_p is not None and T_p > T_ini and T_ini > 0:
                pad_count = T_p - T_ini
                # repeat the first column pad_count times on the left
                first_col = ini[:, 0:1]
                pad_block = np.repeat(first_col, pad_count, axis=1)
                ini_padded = np.hstack([pad_block, ini])
                self.logger.debug(
                    "Right-aligned/padded initial_outputs to match output_matrix_past length",
                    extra={"T_p": T_p, "old_T_ini": T_ini, "new_T_ini": ini_padded.shape[1], "sim_step": sim_step},
                )
            else:
                # Either no past samples or already long enough
                ini_padded = ini.copy() if T_ini > 0 else np.zeros((num_outputs, 0))

            # Helper for saving
            def _save_fig(fig_obj):
                try:
                    output_root = getattr(self.data_logger, "OUTPUT_FOLDER", None)
                    if not output_root:
                        # If no data_logger path, fallback to current working directory
                        output_root = os.getcwd()
                        self.logger.debug("data_logger has no OUTPUT_FOLDER; falling back to cwd",
                                          extra={"cwd": output_root})
                    subdir = os.path.join(output_root, "trajectory_debug")
                    os.makedirs(subdir, exist_ok=True)
                    if sim_step is not None:
                        fname = f"trajectory_debug_step_{sim_step}.png"
                    elif sim_time is not None:
                        try:
                            fname = f"trajectory_debug_time_{float(sim_time):.3f}.png"
                        except Exception:
                            fname = f"trajectory_debug_time_{sim_time}.png"
                    else:
                        fname = "trajectory_debug.png"
                    fullpath = os.path.join(subdir, fname)
                    fig_obj.savefig(fullpath, dpi=200)
                    plt.close(fig_obj)
                    self.logger.info("Saved debug plot",
                                     extra={"path": fullpath, "sim_step": sim_step, "sim_time": sim_time})
                except Exception:
                    # If saving fails, log but don't raise
                    self.logger.exception("Failed to save debug plot")

            # If there are fewer than 3 output rows, fall back to a 2D plot using
            # the first two rows instead of a 3D plot.
            if ini_padded.shape[0] < 3 or out.shape[0] < 3:
                fig = plt.figure(figsize=(8, 6))
                ax = fig.add_subplot(111)
                # Plot initial trajectory in 2D (use padded ini)
                T_ini_p = ini_padded.shape[1] if ini_padded.ndim == 2 else 0
                if T_ini_p > 0:
                    ax.plot(ini_padded[0, :], ini_padded[1, :], color="tab:blue", linewidth=1.8,
                            label="Initial/Past Outputs")
                    ax.scatter(ini_padded[0, :], ini_padded[1, :], color="tab:blue", s=30, alpha=0.9)
                # Plot predicted outputs in 2D
                if T_out > 0:
                    ax.plot(out[0, :], out[1, :], color="tab:orange", linewidth=2.0, label="Predicted Outputs")
                    ax.scatter(out[0, :], out[1, :], color="tab:orange", s=40, edgecolor="k", linewidth=0.2)
                # Reference goal (first column)
                try:
                    goal2 = np.array([ref[0, 0], ref[1, 0]])
                except Exception:
                    ref_flat = np.asarray(ref).reshape(-1, ref.shape[-1])
                    goal2 = ref_flat[:2, 0]
                ax.scatter(goal2[0], goal2[1], color="black", s=80, marker="X", label="Reference Goal")
                if annotate_points:
                    ax.text(goal2[0], goal2[1], "  Goal", color="black", fontsize=9)
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_title("2D Trajectory (fallback)")
                ax.legend()
                plt.tight_layout()
                # Save and close
                _save_fig(fig)
                return

            fig = plt.figure(figsize=(11, 8))
            ax = fig.add_subplot(111, projection="3d")

            # Use only the first 3 rows as X/Y/Z for plotting
            ini_xyz = ini_padded[:3, :] if ini_padded.size else np.zeros((3, 0))
            out_xyz = out[:3, :]

            # Recompute T_ini and T_out after potential padding
            T_ini = ini_xyz.shape[1] if ini_xyz.ndim == 2 else 0
            T_out = out_xyz.shape[1] if out_xyz.ndim == 2 else 0

            # Colormaps for initial vs predicted/out
            cmap = cm.get_cmap("plasma", max(4, T_ini + T_out))
            colors_ini = cmap(np.linspace(0.0, 0.45, max(1, T_ini)))
            colors_out = cmap(np.linspace(0.55, 1.0, max(1, T_out)))

            # Plot initial/past trajectory segments and scatter (if present)
            if T_ini > 0:
                for i in range(max(0, T_ini - 1)):
                    ax.plot(
                        ini_xyz[0, i: i + 2],
                        ini_xyz[1, i: i + 2],
                        ini_xyz[2, i: i + 2],
                        color=colors_ini[i] if i < len(colors_ini) else colors_ini[-1],
                        linewidth=1.8,
                    )
                ax.scatter(
                    ini_xyz[0, :],
                    ini_xyz[1, :],
                    ini_xyz[2, :],
                    color=colors_ini,
                    s=30,
                    depthshade=True,
                    label="Initial/Past Outputs",
                    alpha=0.9,
                )

            # Plot predicted/output trajectory properly (not repeating same full line)
            if T_out > 0:
                for i in range(max(0, T_out - 1)):
                    ax.plot(
                        out_xyz[0, i: i + 2],
                        out_xyz[1, i: i + 2],
                        out_xyz[2, i: i + 2],
                        color=colors_out[i] if i < len(colors_out) else colors_out[-1],
                        linewidth=2.0,
                    )

                ax.scatter(
                    out_xyz[0, :],
                    out_xyz[1, :],
                    out_xyz[2, :],
                    color=colors_out,
                    s=40,
                    marker="o",
                    label="Predicted Outputs",
                    alpha=0.95,
                    edgecolor="k",
                    linewidth=0.2,
                )

                # directional arrows (quivers)
                num_arrows = min(8, max(1, T_out - 1))
                if T_out > 1:
                    idxs = np.linspace(0, T_out - 2, num_arrows).astype(int)
                    for i in idxs:
                        start = out_xyz[:, i]
                        end = out_xyz[:, i + 1]
                        vec = end - start
                        ax.quiver(
                            start[0],
                            start[1],
                            start[2],
                            vec[0],
                            vec[1],
                            vec[2],
                            length=1.0,
                            normalize=False,
                            color=colors_out[i] if i < len(colors_out) else colors_out[-1],
                            arrow_length_ratio=0.3,
                            linewidth=1.0,
                            alpha=0.9,
                        )

            # Reference goal
            try:
                goal = np.array([ref[0][0], ref[1][0], ref[2][0]])
            except Exception:
                ref_flat = np.asarray(ref).reshape(3, -1)
                goal = ref_flat[:, 0]
            ax.scatter(goal[0], goal[1], goal[2], color="black", label="Reference Goal", s=80, marker="X")
            if annotate_points:
                ax.text(goal[0], goal[1], goal[2], "  Goal", color="black", fontsize=9)

            # Plot samples from output_matrix_past (if provided)
            if output_matrix_past is not None:
                try:
                    T_p_local = int(output_matrix_past.shape[0] // num_outputs) if num_outputs > 0 else 0
                except Exception:
                    T_p_local = 0
                for i in range(output_matrix_past.shape[1]):
                    traj = output_matrix_past[:, i].reshape(T_p_local, num_outputs)
                    if traj.shape[1] >= 3:
                        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color="gray", alpha=0.35, linewidth=0.8,
                                label="_nolegend_" if i > 0 else "Past Samples")
                        if annotate_points:
                            ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color="gray", s=10, alpha=0.6)
                            ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color="gray", s=10, alpha=0.6)

            # Plot samples from output_matrix_future (if provided)
            if output_matrix_future is not None:
                T_f = output_matrix_future.shape[0] // num_outputs if num_outputs > 0 else 0
                for i in range(output_matrix_future.shape[1]):
                    traj = output_matrix_future[:, i].reshape(T_f, num_outputs)
                    if traj.shape[1] >= 3:
                        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color="skyblue", alpha=0.35, linewidth=0.8,
                                label="_nolegend_" if i > 0 else "Future Samples")
                        if annotate_points:
                            ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color="skyblue", s=10, alpha=0.6)
                            ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color="skyblue", s=10, alpha=0.6)

            # Annotations for points: sparsify to avoid overlap
            if annotate_points:
                def sparse_indices(length, max_labels_allowed):
                    if length <= max_labels_allowed:
                        return list(range(length))
                    step = max(1, int(np.ceil(length / max_labels_allowed)))
                    return list(range(0, length, step))

                if T_ini > 0:
                    idxs = sparse_indices(T_ini, max_point_labels // 2)
                    for i in idxs:
                        x, y, z = ini_xyz[:, i]
                        ax.text(x, y, z + 0.02, f"I{i}", color="black", fontsize=8)

                if T_out > 0:
                    idxs = sparse_indices(T_out, max_point_labels)
                    for i in idxs:
                        x, y, z = out_xyz[:, i]
                        ax.text(x, y, z + 0.02, f"P{i}", color="black", fontsize=8)

                if T_ini > 0:
                    s = ini_xyz[:, 0]
                    ax.scatter(s[0], s[1], s[2], color="green", s=60, marker="o", label="Start")
                    ax.text(s[0], s[1], s[2] + 0.04, "Start", color="green", fontsize=9)

                if T_out > 0:
                    e = out_xyz[:, -1]
                    ax.scatter(e[0], e[1], e[2], color="red", s=60, marker="s", label="Predicted End")
                    ax.text(e[0], e[1], e[2] + 0.04, "Pred End", color="red", fontsize=9)

            # Labels, title, legend
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_title("Trajectory: initial -> predicted (with sample matrices)")
            try:
                rep_color = colors_out[len(colors_out) // 2]
            except Exception:
                rep_color = cm(0.8)

            legend_elements = [
                Line2D([0], [0], color="black", marker="X", linestyle="None", label="Reference Goal"),
                Line2D([0], [0], color="green", marker="o", linestyle="None", label="Start"),
                Line2D([0], [0], color="red", marker="s", linestyle="None", label="Predicted End"),
                Line2D([0], [0], color="gray", lw=2, label="Past Samples"),
                Line2D([0], [0], color="skyblue", lw=2, label="Future Samples"),
                Line2D([0], [0], color=rep_color, lw=3, label="Initial -> Predicted (time)"),
            ]
            ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(0.0, 1.0))

            plt.tight_layout()
            # save and close instead of plt.show()
            _save_fig(fig)
        except Exception:
            # Catch anything plotting-related and report, don't raise to caller
            self.logger.exception("debug_plot failed")