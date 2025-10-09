# MIT License

# Copyright (c) Julius Beerwerth

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Data-driven Predictive waypoint tracker

Author: Julius Beerwerth, Julius Tischbein
Last Modified: 2025-07-04
"""

# Standard Library
from dataclasses import dataclass

# Third-party
import cvxpy
import numpy as np
from scipy.sparse import block_diag

# Internal
from controllers.data_processing import (
    contextual_sampling,
    random_sampling,
    deterministic_leverage_score_sampling,
)
# from controllers.vehicle.configs import vehicle_dpc_config # Remove import of config class for Hydra

@dataclass
class dpc_data:
    input_matrix: np.ndarray
    output_matrix: np.ndarray

@dataclass
class DPCWeights:
    q_k: np.ndarray
    q_fk: np.ndarray
    r_k: np.ndarray
    r_dk: np.ndarray


class DPC:
    """
    Represents a general Data-driven Predictive Controller (DPC) for
    trajectory tracking.
    """
    def __init__(
        self,
        data,
        config,
        output_dim,
        weights,
        constraint_callback=None,
        debug=False,
    ):
        """
        Initializes an object with parameters, configuration, and data for
        managing and calculating vehicle dynamics, using a receding horizon approach for
        trajectory planning. Maintains reference points, current states, input/output
        history, and intermediate results required for model predictive
        control (DeePC).

        Args:
            data: data matrices used for prediction.
            config: Hydra/OmegaConf config object for controlling model parameters.
            debug: Boolean flag enabling or disabling debug mode for additional
                   logging or diagnostic outputs. Defaults to `False`.
        """
        self.config = config
        self.output_dim = output_dim
        self.weights = weights
        self.data = data

        # DeePC Divide trajectory matrices into past and future
        self.full_input_matrix_past = self.data.input_matrix[
            : self.config.controller.initialization_horizon * self.config.controller.num_inputs
        ]
        self.full_input_matrix_future = self.data.input_matrix[
            self.config.controller.initialization_horizon * self.config.controller.num_inputs:
        ]
        self.full_output_matrix_past = self.data.output_matrix[
            : self.config.controller.initialization_horizon * self.output_dim
        ]
        #todo somewhere the later matrix dimension turns into (241,)
        self.full_output_matrix_future = self.data.output_matrix[
            self.config.controller.initialization_horizon * self.output_dim:
        ]

        #todo make use of yaml settings for debug profiling
        self.debug = debug

        if constraint_callback is not None:
            self.constraint_callback = constraint_callback
        else:
            self.constraint_callback = self.default_constraint_callback

        self.initialize_dpc_problem()
        self.drawn_waypoints = []

    def initialize_dpc_problem(self):
        ctrl = self.config.controller

        # Convert config lists to np.array
        r_k = np.array(ctrl.r_k)
        r_dk = np.array(ctrl.r_dk)
        q_k = np.array(ctrl.q_k)
        q_fk = np.array(ctrl.q_fk)

        #variables self.output_dim needs to replaced by self.output_dim
        # DeePC Variables
        self.future_inputs = cvxpy.Variable(
            (ctrl.num_inputs, ctrl.prediction_horizon)
        )

        self.future_ouputs = cvxpy.Variable(
            (self.output_dim, ctrl.prediction_horizon)
        )

        self.trajectory_weights = cvxpy.Variable(
            ctrl.num_traj,
        )

        self.output_slack_past = cvxpy.Variable(
            (self.output_dim, ctrl.initialization_horizon)
        )
        self.input_slack_past = cvxpy.Variable(
            (ctrl.num_inputs, ctrl.initialization_horizon)
        )
        self.output_slack_future = cvxpy.Variable(
            (self.output_dim, ctrl.prediction_horizon)
        )
        self.input_slack_future = cvxpy.Variable(
            (ctrl.num_inputs, ctrl.prediction_horizon)
        )

        objective = 0.0
        constraints = []

        # DeePC Initialize contextual matrices
        self.input_matrix_past = cvxpy.Parameter(
            (
                ctrl.initialization_horizon * ctrl.num_inputs,
                ctrl.num_traj,
            )
        )
        self.input_matrix_past.value = np.zeros(
            (
                ctrl.initialization_horizon * ctrl.num_inputs,
                ctrl.num_traj,
            )
        )

        self.input_matrix_future = cvxpy.Parameter(
            (
                ctrl.prediction_horizon * ctrl.num_inputs,
                ctrl.num_traj,
            )
        )
        self.input_matrix_future.value = np.zeros(
            (
                ctrl.prediction_horizon * ctrl.num_inputs,
                ctrl.num_traj,
            )
        )

        self.output_matrix_past = cvxpy.Parameter(
            (
                ctrl.initialization_horizon * self.output_dim,
                ctrl.num_traj,
            )
        )
        self.output_matrix_past.value = np.zeros(
            (
                ctrl.initialization_horizon * self.output_dim,
                ctrl.num_traj,
            )
        )

        self.output_matrix_future = cvxpy.Parameter(
            (
                ctrl.prediction_horizon * self.output_dim,
                ctrl.num_traj,
            )
        )
        self.output_matrix_future.value = np.zeros(
            (
                ctrl.prediction_horizon * self.output_dim,
                ctrl.num_traj,
            )
        )

        # DeePC Initialize initial inputs
        self.initial_inputs = cvxpy.Parameter(
            (ctrl.num_inputs, ctrl.initialization_horizon)
        )
        self.initial_inputs.value = np.zeros(
            (ctrl.num_inputs, ctrl.initialization_horizon)
        )

        # DeePC Initialize initial outputs
        self.initial_outputs = cvxpy.Parameter(
            (self.output_dim, ctrl.initialization_horizon)
        )
        self.initial_outputs.value = np.zeros(
            (self.output_dim, ctrl.initialization_horizon)
        )

        # Initialize reference trajectory parameter
        self.reference_trajectory = cvxpy.Parameter(
            (self.output_dim, ctrl.prediction_horizon)
        )
        self.reference_trajectory.value = np.zeros(
            (self.output_dim, ctrl.prediction_horizon)
        )

        # Initializes block diagonal form of R = [R, R, ..., R] (NU*T, NU*T)
        R_block = block_diag(tuple([self.weights.r_k] * ctrl.prediction_horizon))

        # Initializes block diagonal form of Rd = [Rd, ..., Rd] (NU*(T-1), NU*(T-1))
        Rd_block = block_diag(tuple([self.weights.r_dk] * (ctrl.prediction_horizon - 1)))

        # Initializes block diagonal form of Q = [Q, Q, ..., Qf] (NX*T, NX*T)
        Q_block = [self.weights.q_k] * (ctrl.prediction_horizon - 1)
        Q_block.append(self.weights.q_fk)
        Q_block = block_diag(tuple(Q_block))

        # DeePC Initialize regularization weight
        trajecetory_weight_penalty = ctrl.lambda_g

        # DeeCP Initialize slack weight
        output_slack_penalty = ctrl.lambda_sigma
        input_slack_penalty = ctrl.lambda_sigma

        # Formulate and create the finite-horizon optimal control problem (objective function)
        # The FTOCP has the horizon of T timesteps

        # Objective 1: Influence of the control inputs: Inputs u multiplied by the penalty R
        objective += cvxpy.quad_form(cvxpy.vec(self.future_inputs), R_block)

        # Objective 2: Deviation of the vehicle from the reference trajectory
        # weighted by Q, including final Timestep T weighted by Qf
        objective += cvxpy.quad_form(
            cvxpy.vec(self.future_ouputs)
            - cvxpy.vec(self.reference_trajectory),
            Q_block,
        )

        # Objective 3: Difference from one control input to the next control input weighted by Rd
        objective += cvxpy.quad_form(
            cvxpy.vec(cvxpy.diff(self.future_inputs, axis=1)), Rd_block
        )

        # Objective 4: Regularize g
        objective += (
            trajecetory_weight_penalty
            * cvxpy.quad_form(
                self.trajectory_weights,
                np.diag(np.ones(ctrl.num_traj)),
            )
            * ctrl.num_traj
        )

        # Objective 5: Penalize slack
        objective += output_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.output_slack_past),
            np.diag(
                np.ones(
                    self.output_dim
                    * ctrl.initialization_horizon
                )
            ),
        )
        objective += input_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.input_slack_past),
            np.diag(
                np.ones(
                    ctrl.num_inputs * ctrl.initialization_horizon
                )
            ),
        )

        # Constraint 1: DeePC trajectory matrices
        constraints += [
            self.input_matrix_past @ self.trajectory_weights
            == cvxpy.vec(self.initial_inputs),
            self.output_matrix_past @ self.trajectory_weights
            == cvxpy.vec(self.initial_outputs)
            + cvxpy.vec(self.output_slack_past),
            self.input_matrix_future @ self.trajectory_weights
            == cvxpy.vec(self.future_inputs),
            self.output_matrix_future @ self.trajectory_weights
            == cvxpy.vec(self.future_ouputs),
        ]

        constraints += [
            cvxpy.sum(self.trajectory_weights)
            == 1
        ]

        constraints += self.constraint_callback(
            self.initial_inputs,
            self.initial_outputs,
            self.future_inputs,
            self.future_ouputs,
        )

        if ctrl.persistently_exciting:
            num_base_traj = (ctrl.initialization_horizon + ctrl.prediction_horizon)*ctrl.num_inputs
            self.selected_trajectory_count = ctrl.num_traj - num_base_traj
            selected_indices = deterministic_leverage_score_sampling(np.vstack([self.full_input_matrix_past, self.full_input_matrix_future]), num_base_traj)
            not_selected_indices = np.setdiff1d(np.arange(self.full_input_matrix_past.shape[1]), selected_indices)
            self.base_input_matrix_past = self.full_input_matrix_past[:, selected_indices]
            self.base_input_matrix_future = self.full_input_matrix_future[:, selected_indices]
            self.base_output_matrix_past = self.full_output_matrix_past[:, selected_indices]
            self.base_output_matrix_future = self.full_output_matrix_future[:, selected_indices]
            self.full_input_matrix_past = self.full_input_matrix_past[:, not_selected_indices]
            self.full_output_matrix_past = self.full_output_matrix_past[:, not_selected_indices]
            self.full_input_matrix_future = self.full_input_matrix_future[:, not_selected_indices]
            self.full_output_matrix_future = self.full_output_matrix_future[:, not_selected_indices]
        else:
            self.selected_trajectory_count = ctrl.num_traj

        # Sample trajectories or dont
        if ctrl.sampling == "random":
            (
                selected_indices
            ) = random_sampling(
                np.vstack([self.full_input_matrix_past,
                self.full_output_matrix_past,
                self.full_input_matrix_future,
                self.full_output_matrix_future]),
                self.selected_trajectory_count ,
            )
        elif ctrl.sampling == "leverage":
            (
                selected_indices
            ) = deterministic_leverage_score_sampling(
                np.vstack([self.full_input_matrix_past,
                self.full_output_matrix_past,
                self.full_input_matrix_future,
                self.full_output_matrix_future,]),
                self.selected_trajectory_count ,
            )
        else:
            selected_indices = np.arange(self.selected_trajectory_count)

        print("output_matrix_future param shape:", self.output_matrix_future.shape)
        print("base_output_matrix_future shape:", self.base_output_matrix_future.shape)
        print("full_output_matrix_future shape:", self.full_output_matrix_future.shape)
        print("selected_indices:", selected_indices.shape, selected_indices)
        stacked = np.hstack([self.base_output_matrix_future, self.full_output_matrix_future[:, selected_indices]])
        print("stacked shape:", stacked.shape)


        if ctrl.persistently_exciting:
            self.input_matrix_past.value = np.hstack([self.base_input_matrix_past, self.full_input_matrix_past[:, selected_indices]])
            self.input_matrix_future.value = np.hstack([self.base_input_matrix_future, self.full_input_matrix_future[:, selected_indices]])
            self.output_matrix_past.value = np.hstack([self.base_output_matrix_past, self.full_output_matrix_past[:, selected_indices]])
            self.output_matrix_future.value = np.hstack([self.base_output_matrix_future, self.full_output_matrix_future[:, selected_indices]])
        else:
            self.input_matrix_past.value = self.full_input_matrix_past[:, selected_indices]
            self.input_matrix_future.value = self.full_input_matrix_future[:, selected_indices]
            self.output_matrix_past.value = self.full_output_matrix_past[:, selected_indices]
            self.output_matrix_future.value = self.full_output_matrix_future[:, selected_indices]

        self.dpc_problem = cvxpy.Problem(
            cvxpy.Minimize(objective), constraints
        )

    def solve_dpc_problem(
        self, reference_trajectory, initial_inputs, initial_outputs
    ):
        ctrl = self.config.controller

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)

        self.reference_trajectory.value = reference_trajectory
        self.initial_inputs.value = initial_inputs
        self.initial_outputs.value = initial_outputs

        # Apply contextual sampling or use initially sampled trajectories
        if ctrl.sampling == "contextual":
            selected_indices = contextual_sampling(
                self.full_output_matrix_past,
                self.full_output_matrix_future,
                np.matrix.flatten(self.initial_outputs.value, order="F"),
                np.matrix.flatten(self.reference_trajectory.value, order="F"),
                self.selected_trajectory_count,
                self.weights.q_k,
                ctrl.debug)

            if ctrl.persistently_exciting:
                self.input_matrix_past.value = np.hstack(
                    [self.base_input_matrix_past, self.full_input_matrix_past[:, selected_indices]])
                self.input_matrix_future.value = np.hstack(
                    [self.base_input_matrix_future, self.full_input_matrix_future[:, selected_indices]])
                self.output_matrix_past.value = np.hstack(
                    [self.base_output_matrix_past, self.full_output_matrix_past[:, selected_indices]])
                self.output_matrix_future.value = np.hstack(
                    [self.base_output_matrix_future, self.full_output_matrix_future[:, selected_indices]])
            else:
                self.input_matrix_past.value = self.full_input_matrix_past[:, selected_indices]
                self.input_matrix_future.value = self.full_input_matrix_future[:, selected_indices]
                self.output_matrix_past.value = self.full_output_matrix_past[:, selected_indices]
                self.output_matrix_future.value = self.full_output_matrix_future[:, selected_indices]

        # Solve the optimization problem in CVXPY
        self.dpc_problem.solve(
            solver=cvxpy.OSQP, verbose=self.config.verbose, warm_start=True, ignore_dpp=True
        )

        if (
            self.dpc_problem.status == cvxpy.OPTIMAL
            or self.dpc_problem.status == cvxpy.OPTIMAL_INACCURATE
        ):

            future_ouputs = self.future_ouputs.value
            future_inputs = self.future_inputs.value
            trajectory_weights = self.trajectory_weights.value
            output_matrix_past = self.output_matrix_past.value
            output_matrix_future = self.output_matrix_future.value

        else:
            print("Error: Cannot solve optimization problem...")
            self.dpc_problem.solve(
                solver=cvxpy.OSQP, verbose=True, warm_start=True
            )
            future_inputs, future_ouputs = None, None
            trajectory_weights = None
            output_matrix_past = None
            output_matrix_future = None

        return (
            future_inputs,
            future_ouputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
        )

    def default_constraint_callback(
        self, past_inputs, past_outputs, future_inputs, future_ouputs
    ):
        constraints = []
        return constraints
