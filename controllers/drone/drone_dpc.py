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
        data: np.ndarray,
        config,
    ):
        self.config = config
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
            self.config.NUM_OUTPUTS = (self.config.NUM_OUTPUTS + self.config.NUM_INPUTS) #todo this statement does not make sense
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


    @staticmethod
    def pad_reference_trajectory(reference_trajectory: np.ndarray, num_outputs: int) -> np.ndarray:
        """
        Pad reference trajectory (positions only) to shape (num_outputs, T).

        Args:
            reference_trajectory (np.ndarray): shape (3, T)
            num_outputs (int): expected number of outputs

        Returns:
            np.ndarray: shape (num_outputs, T)
        """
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
        """
        Plan the next drone trajectory using DeePC.

        Args:
            state (np.ndarray): Current state of the drone (not used here).
            initial_inputs (np.ndarray): Past control input history (NUM_INPUTS x H_init).
            initial_outputs (np.ndarray): Past system output history (NUM_OUTPUTS x H_init).
            reference_trajectory (np.ndarray): Explicit reference trajectory (NUM_OUTPUTS x T).

        Returns:
            Tuple of roll, pitch, yaw, thrust, x, y, z arrays for the prediction horizon.
        """
        # Pad reference trajectory to NUM_OUTPUTS
        reference_trajectory = self.pad_reference_trajectory(reference_trajectory, self.config.NUM_OUTPUTS)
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


