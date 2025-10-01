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

import cvxpy
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Tuple, NamedTuple

from collections import deque
from dataclasses import dataclass


@dataclass
class DPCConfig:
    """Configuration parameters for DPC predictor (constants in ALL_CAPS)."""
    NUM_TRAJECTORIES: int = 1
    NUM_TRAJ: int = 1  # You can set other defaults as needed
    LAMBDA_G: float = 1.0
    LAMBDA_SIGMA: float = 1.0
    INITIALIZATION_HORIZON: int = 10
    PREDICTION_HORIZON: int = 10
    NUM_INPUTS: int = 4
    NUM_OUTPUTS: int = 3
    DEBUG: bool = False


class OptimizationVars(NamedTuple):
    """Container for optimization variables"""
    outputs: cvxpy.Variable
    g: cvxpy.Variable
    sigma_y: cvxpy.Variable
    sigma_u: cvxpy.Variable


@dataclass
class DeepcData:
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


def get_nparray_from_matrix(x):
    """Flatten input to a 1D numpy array."""
    return np.array(x).flatten()


class DPCPredictor:
    """
    Dynamic Single Track MPC Controller, uses the ST model from Common Road

    All vehicle poses used by the planner should be in the map frame.

    Args:
        data: DeePC Hankel matrices for input and output.
        config: Configuration object with required controller parameters.
        debug: Enable debugging output/plotting if True.

    Attributes:
        waypoints (numpy.ndarray [N x 4]): static list of waypoints, columns
        are [x, y, velocity, heading]
    """

    def __init__(self, data: 'DeepcData', config: DPCConfig, debug: bool = False) -> None:
        """Initialize the DPC predictor.

        Args:
            data: Hankel matrices for input and output
            config: Controller configuration parameters
            debug: Enable debug output
        """

        self.data = data
        self.config = config
        self.debug = debug

        # Initialize state tracking
        self._initialize_state_tracking()

        # Initialize debug plotting if needed
        if self.debug:
            self.fig, self.ax = plt.subplots()

    def _initialize_state_tracking(self) -> None:
        """Initialize state tracking variables."""
        self.initial_inputs = [
            deque(maxlen=self.config.INITIALIZATION_HORIZON) for _ in range(2)
        ]
        self.initial_outputs = [
            deque(maxlen=self.config.INITIALIZATION_HORIZON) for _ in range(4)
        ]
        self.last_acceleration = 0.0
        self.steering_delta = None
        self.acceleration = None
        self.steering_angle = None
        self.reference_path = None
        self.position_x = None
        self.position_y = None
        self.initialization_complete = False
        self.drawn_waypoints = []

    def predict_outputs(
            self,
            initial_inputs: np.ndarray,
            normalized_outputs: np.ndarray,
            future_inputs: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Predicts future outputs using DPC optimization.

        Args:
            initial_inputs (np.ndarray):
                1D array of past control inputs, flattened.
                Shape: (NUM_INPUTS * INITIALIZATION_HORIZON).
                This should contain the most recent control input values, ordered by input dimension and time.
                Example: [u1_t0, u2_t0, ..., uN_t0, u1_t1, u2_t1, ..., uN_tH]
            normalized_outputs (np.ndarray):
                2D array of past system outputs, normalized if applicable.
                Shape: (NUM_OUTPUTS, INITIALIZATION_HORIZON).
                Each column corresponds to a time step, each row to an output variable.
                Example: for a drone, rows might be [x, y, z, yaw], columns are time steps.
            future_inputs (np.ndarray):
                1D array of planned future control inputs, flattened.
                Shape: (NUM_INPUTS * PREDICTION_HORIZON).
                This should contain the sequence of control actions intended for the prediction horizon.

        Returns:
            predicted_outputs (np.ndarray or None):
                Predicted future outputs over the prediction horizon,
                shape (NUM_OUTPUTS, PREDICTION_HORIZON), or None if the optimization fails.
            g (np.ndarray or None):
                Solution vector for DeePC trajectory coefficients, or None if the optimization fails.
        """
        # Initialize optimization variables
        outputs, g, sigma_y, sigma_u = self._create_optimization_variables()

        # Build objective function
        objective = self._build_objective_function(g, sigma_y, sigma_u)

        # Create optimization constraints
        constraints = self._create_constraints(
            g, initial_inputs, normalized_outputs, future_inputs,
            outputs, sigma_y, sigma_u
        )

        # Solve optimization problem
        predicted_outputs = self._solve_optimization(objective, constraints, outputs)

        return predicted_outputs, g.value

    def _create_optimization_variables(self) -> Tuple[cvxpy.Variable, ...]:
        """Creates and returns optimization variables."""
        outputs = cvxpy.Variable((self.config.NUM_OUTPUTS, self.config.PREDICTION_HORIZON))
        g = cvxpy.Variable(self.data.input_matrix.shape[1])
        sigma_y = cvxpy.Variable((self.config.NUM_OUTPUTS, self.config.INITIALIZATION_HORIZON))
        sigma_u = cvxpy.Variable((self.config.NUM_INPUTS, self.config.INITIALIZATION_HORIZON))
        return outputs, g, sigma_y, sigma_u

    def _build_objective_function(self, g: cvxpy.Variable,
                                  sigma_y: cvxpy.Variable,
                                  sigma_u: cvxpy.Variable) -> cvxpy.Expression:
        """Builds and returns the optimization objective function."""
        lambda_g = self.config.LAMBDA_G
        lambda_sigma = self.config.LAMBDA_SIGMA

        g_objective = (lambda_g * cvxpy.quad_form(g, np.diag(np.ones(g.shape[0])))
                       * np.sqrt(self.config.NUM_TRAJ))

        sigma_y_objective = (lambda_sigma * cvxpy.quad_form(
            cvxpy.vec(sigma_y, "F"),
            np.diag(np.ones(self.config.NUM_OUTPUTS * self.config.INITIALIZATION_HORIZON))
        ))

        sigma_u_objective = (lambda_sigma * cvxpy.quad_form(
            cvxpy.vec(sigma_u, "F"),
            np.diag(np.ones(self.config.NUM_INPUTS * self.config.INITIALIZATION_HORIZON))
        ))

        return g_objective + sigma_y_objective + sigma_u_objective

    def _create_constraints(self, g: cvxpy.Variable,
                            initial_inputs: np.ndarray,
                            normalized_outputs: np.ndarray,
                            future_inputs: np.ndarray,
                            outputs: cvxpy.Variable,
                            sigma_y: cvxpy.Variable,
                            sigma_u: cvxpy.Variable) -> list:
        """Creates and returns optimization constraints."""
        init_horizon = self.config.INITIALIZATION_HORIZON
        num_inputs = self.config.NUM_INPUTS
        num_outputs = self.config.NUM_OUTPUTS

        return [
            self.data.input_matrix[:init_horizon * num_inputs] @ g ==
            cvxpy.vec(initial_inputs, "F") + cvxpy.vec(sigma_u, "F"),

            self.data.output_matrix[:init_horizon * num_outputs] @ g ==
            cvxpy.vec(normalized_outputs, "F") + cvxpy.vec(sigma_y, "F"),

            self.data.input_matrix[init_horizon * num_inputs:] @ g ==
            cvxpy.vec(future_inputs, "F"),

            self.data.output_matrix[init_horizon * num_outputs:] @ g ==
            cvxpy.vec(outputs, "F")
        ]

    def _solve_optimization(self, objective: cvxpy.Expression,
                            constraints: list,
                            outputs: cvxpy.Variable) -> Optional[np.ndarray]:
        """Solves the optimization problem and returns predicted outputs."""
        SOLVER_EPS = 1e-3

        self.prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.prob.solve(
            solver=cvxpy.OSQP,
            verbose=False,
            warm_start=True,
            eps_abs=SOLVER_EPS,
            eps_rel=SOLVER_EPS
        )

        if self.prob.status in [cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE]:
            return outputs.value

        print("Error: Cannot solve optimization problem...")
        return None
