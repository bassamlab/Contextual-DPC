from copy import deepcopy
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.lines import Line2D

from controllers.base.dpc import DPC, dpc_data, DPCWeights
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

class DroneDPC:
    """
    High-level Data-enabled Predictive Control (DeePC) wrapper for drone trajectory tracking.

    This class prepares input and output data, normalizes and aligns it, sets up DeePC,
    and provides methods to plan future drone trajectories.
    """

    def __init__(
        self,
        data: np.ndarray,
        cfg,
    ):
        self.cfg = cfg
        self.ctrl = self.cfg.controller  # shortcut for dot access


        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None

        # Build input/output matrices, possibly for control-affine systems
        if self.ctrl.control_affine:
            # Expand outputs and cost matrices for control-affine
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

        # DeePC Normalize initial positions to always be [0, 0]
        if self.ctrl.alignment:
            self.full_input_matrix, self.full_output_matrix = align_drone_data(
                self.full_input_matrix,
                self.full_output_matrix,
                self.ctrl.initialization_horizon,
                self.output_dim,
            )

        # matrice normalization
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

        data_matrix = dpc_data(self.full_input_matrix, self.full_output_matrix)
        self.dpc_weights = DPCWeights(
            q_k=self.q_k,
            q_fk=self.q_fk,
            r_k=self.r_k,
            r_dk=self.r_dk,
        )

        self.dpc = DPC(
            debug=self.ctrl.debug,
            data=data_matrix,
            config=self.cfg,
            output_dim = self.output_dim,
            weights=self.dpc_weights,
            constraint_callback=self.drone_constraints,
        )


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
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        reference_trajectory = self.pad_reference_trajectory(reference_trajectory, self.output_dim)
        self.ref_path = deepcopy(reference_trajectory)

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)
        if self.ctrl.alignment:
            u0 = initial_inputs[:, -1].copy()
            x0 = initial_outputs[:, -1].copy()

            initial_inputs = align_drone_inputs(initial_inputs, u0, x0)
            initial_outputs = align_drone_outputs(
                initial_outputs, u0, x0, self.output_dim
            )
            reference_trajectory = align_drone_outputs(
                reference_trajectory, u0, x0, self.output_dim
            )

        if self.ctrl.normalization:
            initial_inputs = normalize_inputs(
                initial_inputs,
                self.input_mean,
                self.input_std,
                self.ctrl.num_inputs,
            )
            initial_outputs = normalize_outputs(
                initial_outputs,
                self.output_mean,
                self.output_std,
                self.output_dim,
            )
            reference_trajectory = normalize_outputs(
                reference_trajectory,
                self.output_mean,
                self.output_std,
                self.output_dim,
            )

        # call solver
        result = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs
        )

        # Handle solver failure: solver may return None when it fails to find a solution.
        # Avoid unpacking None and provide a safe fallback so the rest of the code doesn't crash.
        if result is None or (isinstance(result, tuple) and any(r is None for r in result)):
            msg = "DPC solver returned None (failed to find a solution). Using fallback: repeat last known input/output over the horizon."
            if hasattr(self.ctrl, "debug") and self.ctrl.debug:
                print(msg)

            # Build safe fallback values:
            # - inputs: repeat last known input column across prediction horizon
            # - outputs: repeat last known output column across prediction horizon
            horizon = getattr(self.ctrl, "prediction_horizon", initial_inputs.shape[1])
            # safe last input
            try:
                last_u = initial_inputs[:, -1]
            except Exception:
                last_u = np.zeros((getattr(self.ctrl, "num_inputs", initial_inputs.shape[0]),))
            # safe last output
            try:
                last_y = initial_outputs[:, -1]
            except Exception:
                last_y = np.zeros((self.output_dim,))

            inputs = np.tile(last_u.reshape(-1, 1), (1, horizon))
            outputs = np.tile(last_y.reshape(-1, 1), (1, horizon))

            trajectory_weights = np.zeros((self.output_dim, horizon))
            output_matrix_past = None
            output_matrix_future = None
        else:
            # Unpack normally
            (
                inputs,
                outputs,
                trajectory_weights,
                output_matrix_past,
                output_matrix_future,
            ) = result

        if self.ctrl.debug:
            self.debug_plot(
                reference_trajectory,
                initial_inputs,
                initial_outputs,
                inputs,
                outputs,
                self.output_dim,
                output_matrix_past,
                output_matrix_future,
            )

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

        return roll, pitch, yaw, thrust, x, y, z

    def deques_to_padded_array(deques, pad_value=0.0):
        # Find the intended length (horizon) from non-empty deques, or set explicitly
        horizon = max((len(dq) for dq in deques), default=0)
        if horizon == 0:
            horizon = 3  # Set as needed, or use self.cfg.controller.initialization_horizon

        out = []
        for dq in deques:
            lst = list(dq)
            if len(lst) < horizon:
                lst = ([pad_value] * (horizon - len(lst))) + lst
            out.append(lst)
        return np.array(out)

    def drone_constraints(
        self,
        initial_incremental_inputs,
        initial_extended_outputs,
        inputs,
        outputs,
    ):
        constraints = []
        horizon = inputs.shape[1]
        num_inputs = inputs.shape[0]
        num_outputs = outputs.shape[0] - num_inputs

        if False and self.ctrl.control_affine:
            last_u = initial_extended_outputs[
                -num_inputs:, -1
            ]

            for i in range(num_inputs):
                predicted_u = last_u[i]
                for k in range(horizon):
                    predicted_u = predicted_u + inputs[i, k]
                    output_u = outputs[num_outputs + i, k]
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
            max_point_labels=20,
            annotate_points=True,
    ):
        """
        Improved debug plotting helper for 3D trajectories.

        - Fixes a bug where the output trajectory was plotted multiple times.
        - Adds more data labels (configurable with max_point_labels).
        - Draws arrows showing direction along the predicted/output trajectory.
        - Labels start, intermediate, and end points (sparsified to avoid clutter).
        - Colors the initial and predicted segments with a continuous colormap.
        - Plots samples from output_matrix_past / output_matrix_future and labels
          their start/end points lightly.
        - Adds a clean legend using proxy artists.

        Parameters max_point_labels and annotate_points are optional helpers to
        control labeling density and whether to annotate at all.
        """
        # Convert to arrays
        ref = np.array(reference_trajectory)
        ini = np.array(initial_outputs)
        out = np.array(outputs)

        # Basic dims
        T_ini = ini.shape[1] if ini.ndim == 2 else 0
        T_out = out.shape[1] if out.ndim == 2 else 0

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        # Colormaps for initial vs predicted/out
        cmap = cm.get_cmap("plasma", max(4, T_ini + T_out))
        colors_ini = cmap(np.linspace(0.0, 0.45, max(1, T_ini)))
        colors_out = cmap(np.linspace(0.55, 1.0, max(1, T_out)))

        # Plot initial trajectory segments and scatter (if present)
        if T_ini > 0:
            # Line segments with per-step colors
            for i in range(max(0, T_ini - 1)):
                ax.plot(
                    ini[0, i: i + 2],
                    ini[1, i: i + 2],
                    ini[2, i: i + 2],
                    color=colors_ini[i],
                    linewidth=1.8,
                )
            # Scatter initial points
            ax.scatter(
                ini[0, :],
                ini[1, :],
                ini[2, :],
                color=colors_ini,
                s=30,
                depthshade=True,
                label="Initial Outputs",
                alpha=0.9,
            )

        # Plot predicted/output trajectory properly (not repeating same full line)
        if T_out > 0:
            # Plot each small segment with its own color to show time progression
            for i in range(max(0, T_out - 1)):
                ax.plot(
                    out[0, i: i + 2],
                    out[1, i: i + 2],
                    out[2, i: i + 2],
                    color=colors_out[i],
                    linewidth=2.0,
                )

            # Scatter/markers along the output trajectory
            ax.scatter(
                out[0, :],
                out[1, :],
                out[2, :],
                color=colors_out,
                s=40,
                marker="o",
                label="Predicted Outputs",
                alpha=0.95,
                edgecolor="k",
                linewidth=0.2,
            )

            # Add directional arrows (quivers) at a few points to indicate motion direction
            # Choose at most 8 arrows spaced along the trajectory
            num_arrows = min(8, max(1, T_out - 1))
            if T_out > 1:
                idxs = np.linspace(0, T_out - 2, num_arrows).astype(int)
                for i in idxs:
                    start = out[:, i]
                    end = out[:, i + 1]
                    vec = end - start
                    # scale down for visibility
                    ax.quiver(
                        start[0],
                        start[1],
                        start[2],
                        vec[0],
                        vec[1],
                        vec[2],
                        length=1.0,
                        normalize=False,
                        color=colors_out[i],
                        arrow_length_ratio=0.3,
                        linewidth=1.0,
                        alpha=0.9,
                    )

        # Plot reference goal (assumes ref shape [3, ...] or [[x],[y],[z]])
        try:
            goal = np.array([ref[0][0], ref[1][0], ref[2][0]])
        except Exception:
            # Fallback: try flatten
            ref_flat = np.asarray(ref).reshape(3, -1)
            goal = ref_flat[:, 0]
        ax.scatter(
            goal[0],
            goal[1],
            goal[2],
            color="black",
            label="Reference Goal",
            s=80,
            marker="X",
        )
        # label the goal
        if annotate_points:
            ax.text(goal[0], goal[1], goal[2], "  Goal", color="black", fontsize=9)

        # Plot samples from output_matrix_past (if provided)
        if output_matrix_past is not None:
            T_p = output_matrix_past.shape[0] // num_outputs
            for i in range(output_matrix_past.shape[1]):
                traj = output_matrix_past[:, i].reshape(T_p, num_outputs)
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    traj[:, 2],
                    color="gray",
                    alpha=0.35,
                    linewidth=0.8,
                    label="_nolegend_" if i > 0 else "Past Samples",
                )
                # lightly mark start/end of each sample
                if annotate_points:
                    ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color="gray", s=10, alpha=0.6)
                    ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color="gray", s=10, alpha=0.6)

        # Plot samples from output_matrix_future (if provided)
        if output_matrix_future is not None:
            T_f = output_matrix_future.shape[0] // num_outputs
            for i in range(output_matrix_future.shape[1]):
                traj = output_matrix_future[:, i].reshape(T_f, num_outputs)
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    traj[:, 2],
                    color="skyblue",
                    alpha=0.35,
                    linewidth=0.8,
                    label="_nolegend_" if i > 0 else "Future Samples",
                )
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

            # Label initial points sparsely
            if T_ini > 0:
                idxs = sparse_indices(T_ini, max_point_labels // 2)
                for i in idxs:
                    x, y, z = ini[:, i]
                    ax.text(x, y, z + 0.02, f"I{i}", color="black", fontsize=8)

            # Label predicted output points sparsely
            if T_out > 0:
                idxs = sparse_indices(T_out, max_point_labels)
                for i in idxs:
                    x, y, z = out[:, i]
                    ax.text(x, y, z + 0.02, f"P{i}", color="black", fontsize=8)

            # Label start and end explicitly
            if T_ini > 0:
                s = ini[:, 0]
                ax.scatter(s[0], s[1], s[2], color="green", s=60, marker="o", label="Start")
                ax.text(s[0], s[1], s[2] + 0.04, "Start", color="green", fontsize=9)

            if T_out > 0:
                e = out[:, -1]
                ax.scatter(e[0], e[1], e[2], color="red", s=60, marker="s", label="Predicted End")
                ax.text(e[0], e[1], e[2] + 0.04, "Pred End", color="red", fontsize=9)

        # Labels, title, legend
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Trajectory: initial -> predicted (with sample matrices)")
        try:
            # colors_out is created earlier as an array of RGBA tuples; use its middle entry
            rep_color = colors_out[len(colors_out) // 2]
        except Exception:
            # fallback to a color from the cmap if colors_out isn't available for some reason
            rep_color = cmap(0.8)

        # Create a nicer legend using proxy artists to avoid repeated entries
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
        plt.show()