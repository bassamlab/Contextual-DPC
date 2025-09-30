# MIT License

# Copyright (c) Hongrui Zheng, Johannes Betz

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Dynamic Single Track MPC waypoint tracker

Author: Hongrui Zheng, Johannes Betz, Ahmad Amine, Julius Beerwerth
Last Modified: 15/10/24
"""

#TODO improve input output definition

import cvxpy
import matplotlib.pyplot as plt
import numpy as np

from collections import deque
from dataclasses import dataclass


@dataclass
class deepc_data:
    """
    Data container for DeePC (Data-enabled Predictive Control) input and output Hankel matrices.

    Attributes:
        input_matrix (np.ndarray): Hankel matrix of past input trajectories.
            Shape is (NUM_INPUTS * (INITIALIZATION_HORIZON + PREDICTION_HORIZON), N),
            where N is the number of available trajectories.
        output_matrix (np.ndarray): Hankel matrix of past output trajectories.
            Shape is (NUM_OUTPUTS * (INITIALIZATION_HORIZON + PREDICTION_HORIZON), N),
            where N is the number of available trajectories.
    """
    input_matrix: np.ndarray
    output_matrix: np.ndarray


#TODO investigate if a generalized state system can be created, or on that can easily be configured through parameters
# * For a example a dictionary file might also be sufficient and more adaptable
@dataclass
class State:
    """
    Vehicle state container.

    Attributes:
        x (float): X position in the map frame.
        y (float): Y position in the map frame.
        delta (float): Steering angle [rad].
        v (float): Longitudinal velocity [m/s].
        yaw (float): Heading angle [rad].
        yawrate (float): Yaw rate [rad/s].
        beta (float): Sideslip angle [rad].
    """
    x: float = 0.0
    y: float = 0.0
    delta: float = 0.0
    v: float = 0.0
    yaw: float = 0.0
    yawrate: float = 0.0
    beta: float = 0.0


class DPCPredictor:
    """
    Dynamic Single Track MPC Controller, uses the ST model from Common Road

    All vehicle pose used by the planner should be in the map frame.

    Args:
        data: DeePC Hankel matrices for input and output.
        config: Configuration object with required controller parameters.
        debug: Enable debugging output/plotting if True.

    Attributes:
        waypoints (numpy.ndarray [N x 4]): static list of waypoints, columns
        are [x, y, velocity, heading]
    """

    def __init__(
        self,
        data,
        config,
        debug=False,
    ):
        self.data = data
        self.config = config
        self.initial_inputs = [
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
        ]
        self.initial_outputs = [
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
            deque(maxlen=self.config.INITIALIZATION_HORIZON),
        ]

        #TODO investigate configuration settings bellow
        self.last_accl = 0.0
        self.odelta_v = None
        self.oa = None
        self.odelta = None
        self.ref_path = None
        self.ox = None
        self.oy = None
        self.init_flag = 0
        self.debug = debug
        # self.mpc_prob_init_kinematic()

        self.drawn_waypoints = []

        if self.config.DEBUG:
            self.fig, self.ax = plt.subplots()

    def predict_outputs(
        self, initial_inputs, normalized_outputs, future_inputs
    ):

        """
        Args:
            initial_inputs (np.ndarray):
                1D array of past control inputs, flattened.
                Shape: (NUM_INPUTS * INITIALIZATION_HORIZON,).
                This should contain the most recent control input values, ordered by input dimension and time.
                Example: [u1_t0, u2_t0, ..., uN_t0, u1_t1, u2_t1, ..., uN_tH]
            normalized_outputs (np.ndarray):
                2D array of past system outputs, normalized if applicable.
                Shape: (NUM_OUTPUTS, INITIALIZATION_HORIZON).
                Each column corresponds to a time step, each row to an output variable.
                Example: for a drone, rows might be [x, y, z, yaw], columns are time steps.
            future_inputs (np.ndarray):
                1D array of planned future control inputs, flattened.
                Shape: (NUM_INPUTS * PREDICTION_HORIZON,).
                This should contain the sequence of control actions intended for the prediction horizon.

        Returns:
            predicted_outputs (np.ndarray or None):
                Predicted future outputs over the prediction horizon,
                shape (NUM_OUTPUTS, PREDICTION_HORIZON), or None if the optimization fails.
            g (np.ndarray or None):
                Solution vector for DeePC trajectory coefficients, or None if the optimization fails.
        """

        # Define CVXPY Variables
        outputs = cvxpy.Variable(
            (self.config.NUM_OUTPUTS, self.config.PREDICTION_HORIZON)
        )
        g = cvxpy.Variable(self.data.input_matrix.shape[1])
        sigma_y = cvxpy.Variable(
            (self.config.NUM_OUTPUTS, self.config.INITIALIZATION_HORIZON)
        )  # DeePCslack variable
        sigma_u = cvxpy.Variable(
            (self.config.NUM_INPUTS, self.config.INITIALIZATION_HORIZON)
        )  # DeePCslack variable
        lambda_g = self.config.LAMBDA_G
        lambda_sigma_y = self.config.LAMBDA_SIGMA
        lambda_sigma_u = self.config.LAMBDA_SIGMA

        # Objective function (example: sum of squares of `g`)
        objective = (
            lambda_g
            * cvxpy.quad_form(g, np.diag(np.ones(g.shape[0])))
            * np.sqrt(self.config.NUM_TRAJ)
        )
        objective += lambda_sigma_y * cvxpy.quad_form(
            cvxpy.vec(sigma_y, "F"),
            np.diag(
                np.ones(
                    self.config.NUM_OUTPUTS
                    * self.config.INITIALIZATION_HORIZON
                )
            ),
        )
        objective += lambda_sigma_u * cvxpy.quad_form(
            cvxpy.vec(sigma_u, "F"),
            np.diag(
                np.ones(
                    self.config.NUM_INPUTS * self.config.INITIALIZATION_HORIZON
                )
            ),
        )
        # objective = cvxpy.norm1(g)

        # Constraints based on DeePC's input/output matrices
        constraints = [
            self.data.input_matrix[
                : self.config.INITIALIZATION_HORIZON * self.config.NUM_INPUTS,
                :,
            ]
            @ g
            == cvxpy.vec(initial_inputs, "F") + cvxpy.vec(sigma_u, "F"),
            self.data.output_matrix[
                : self.config.INITIALIZATION_HORIZON * self.config.NUM_OUTPUTS,
                :,
            ]
            @ g
            == cvxpy.vec(normalized_outputs, "F") + cvxpy.vec(sigma_y, "F"),
            self.data.input_matrix[
                self.config.INITIALIZATION_HORIZON * self.config.NUM_INPUTS:
            ]
            @ g
            == cvxpy.vec(future_inputs, "F"),
            self.data.output_matrix[
                self.config.INITIALIZATION_HORIZON * self.config.NUM_OUTPUTS:
            ]
            @ g
            == cvxpy.vec(outputs, "F"),
            # sum(g) == 1
        ]

        # Solve the optimization problem
        self.prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.prob.solve(
            solver=cvxpy.OSQP,
            verbose=False,
            warm_start=True,
            eps_abs=1e-3,
            eps_rel=1e-3,
        )

        if (
            self.prob.status == cvxpy.OPTIMAL
            or self.prob.status == cvxpy.OPTIMAL_INACCURATE
        ):
            # Postprocess outputs
            predicted_outputs = outputs.value

        else:
            print("Error: Cannot solve optimization problem...")
            predicted_outputs = None
        return predicted_outputs, g.value

    def get_nparray_from_matrix(self, x):
        """Flatten input to a 1D numpy array."""
        return np.array(x).flatten()
