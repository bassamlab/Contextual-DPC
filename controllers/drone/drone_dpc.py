from copy import deepcopy
from typing import Optional, Tuple

import numpy as np
from matplotlib import pyplot as plt, cm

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
            self.full_input_matrix, self.full_output_matrix = make_control_affine_input_output_matrices(
                data,
                self.ctrl.initialization_horizon,
                self.ctrl.prediction_horizon,
                self.ctrl.num_inputs,
            )
            # Expand outputs and cost matrices for control-affine
            self.output_dim = self.ctrl.num_outputs + self.ctrl.num_inputs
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

        (
            inputs,
            outputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
        ) = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs
        )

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
    ):
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        ref = np.array(reference_trajectory)
        ini = np.array(initial_outputs)
        out = np.array(outputs)

        T_ini = ini.shape[1]
        T_out = out.shape[1]

        cmap = cm.get_cmap("plasma", T_ini + T_out)
        colors_ini = cmap(np.linspace(0.0, 0.5, T_ini))
        colors_out = cmap(np.linspace(0.5, 1.0, T_out))

        for i in range(T_ini - 1):
            ax.plot(
                ini[0, i: i + 2],
                ini[1, i: i + 2],
                ini[2, i: i + 2],
                color=colors_ini[i],
            )

        for i in range(T_out - 1):
            ax.plot(out[0, :], out[1, :], out[2, :], color=colors_out[i])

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