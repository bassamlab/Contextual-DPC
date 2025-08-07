# MIT License

# Copyright (c) Hongrui Zheng, Johannes Betz

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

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

import math
from dataclasses import dataclass, field
from typing import Tuple
from numpy.typing import NDArray
import csv
import matplotlib.pyplot as plt
import cvxpy
import numpy as np
import copy
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix, diags
from collections import deque
from controllers.vehicle.configs import vehicle_dpc_config


@dataclass
class deepc_data:
    input_matrix: np.ndarray
    output_matrix: np.ndarray


@dataclass
class State:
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
        waypoints (numpy.ndarray [N x 4], optional): static waypoints to track
        mass, l_f, l_r, h_CoG, c_f, c_r, Iz, mu

    Attributes:
        waypoints (numpy.ndarray [N x 4]): static list of waypoints, columns are [x, y, velocity, heading]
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

    def predict_outputs(self, initial_inputs, normalized_outputs, future_inputs):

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
                np.ones(self.config.NUM_OUTPUTS * self.config.INITIALIZATION_HORIZON)
            ),
        )
        objective += lambda_sigma_u * cvxpy.quad_form(
            cvxpy.vec(sigma_u, "F"),
            np.diag(
                np.ones(self.config.NUM_INPUTS * self.config.INITIALIZATION_HORIZON)
            ),
        )
        # objective = cvxpy.norm1(g)

        # Constraints based on DeePC's input/output matrices
        constraints = [
            self.data.input_matrix[
                : self.config.INITIALIZATION_HORIZON * self.config.NUM_INPUTS, :
            ]
            @ g
            == cvxpy.vec(initial_inputs, "F") + cvxpy.vec(sigma_u, "F"),
            self.data.output_matrix[
                : self.config.INITIALIZATION_HORIZON * self.config.NUM_OUTPUTS, :
            ]
            @ g
            == cvxpy.vec(normalized_outputs, "F") + cvxpy.vec(sigma_y, "F"),
            self.data.input_matrix[
                self.config.INITIALIZATION_HORIZON * self.config.NUM_INPUTS :
            ]
            @ g
            == cvxpy.vec(future_inputs, "F"),
            self.data.output_matrix[
                self.config.INITIALIZATION_HORIZON * self.config.NUM_OUTPUTS :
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
        return np.array(x).flatten()
