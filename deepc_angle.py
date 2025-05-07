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
from copy import deepcopy
import csv
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import cvxpy
import numpy as np
import copy
import pygame
import f1tenth_planning.control.deepc.data_processing as dp
from f1tenth_planning.utils.utils import nearest_point
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix, diags
from collections import deque


@dataclass
class deepc_config_angle:
    NXK: int = 4  # length of kinematic state vector: z = [x, y, v, yaw]
    NU: int = 2  # length of input vector: u = = [steering speed, acceleration]
    TK: int = 5  # finite time horizon length kinematic
    T_INI: int = 5  # number of past inputs and outputs used for implicit state estimation
    NUM_TRAJ = 70  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([0.1, 1])
    )  # input cost matrix, penalty for inputs - [accel, steering_speed]
    R_DK: list = field(
        default_factory=lambda: np.diag([0.1, 10])
    )  # input difference cost matrix, penalty for change of inputs - [accel, steering_speed]
    Q_K: list = field(
        default_factory=lambda: np.diag([10, 10, 1.0, 1.0])
    )  # state error cost matrix, for the the next (T) prediction time steps [x, y, v, yaw]
    Q_FK: list = field(
        default_factory=lambda: np.diag([10, 10, 1.0, 1.0])
    )  # final state error matrix, penalty  for the final state constraints: [x, y, v, yaw]
    LAMBDA_G: float = 10.0  # Weight for regularization of g
    LAMBDA_SIGMA: float = 100  # Weight for slack variable sigma
    N_IND_SEARCH: int = 20  # Search index number
    DTK: float = 0.1  # time step [s] kinematic
    # DLK: float = 0.03  # dist step [m] kinematic
    DLK: float = 0.2  # dist step [m] kinematic
    LENGTH: float = 0.58  # Length of the vehicle [m]
    WIDTH: float = 0.31  # Width of the vehicle [m]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # maximum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MAX_DSTEER: float = np.deg2rad(180.0)  # maximum steering speed [rad/s]
    MAX_SPEED: float = 9.0  # maximum speed [m/s]
    MIN_SPEED: float = 0.0  # minimum backward speed [m/s]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    #FILEPATH = "data/paper/inputs_outputs1.csv"
    SAMPLING = None
    PLOT_WINDOW_SIZE = (600, 600)
    DEBUG = False
    VERBOSE = False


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


class DeePCPlannerAngle:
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
            track,
            data,
            config=deepc_config_angle(),
            params=np.array(
                [3.74, 0.15875, 0.17145, 0.074, 4.718, 5.4562, 0.04712, 1.0489]
            ),
            debug=False,
    ):
        self.waypoints = [
            track.raceline.xs,
            track.raceline.ys,
            track.raceline.yaws,
            track.raceline.vxs,
        ]
        self.data = data
        self.config = config
        self.vehicle_params = params
        self.initial_inputs = [deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI)]
        self.initial_outputs = [deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI),
                                deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI)]
        self.last_accl = 0.0
        self.odelta_v = None
        self.oa = None
        self.odelta = None
        self.ref_path = None
        self.ox = None
        self.oy = None
        self.init_flag = 0
        self.debug = debug
        self.mpc_prob_init_kinematic()

        self.initial_outputs_plot = None
        self.reference_trajectory_plot = None
        self.predicted_outputs_plot = None
        self.g_plot = None
        self.output_matrix_plot = None

        self.drawn_waypoints = []

    def render_waypoints(self, e):
        """
        update waypoints being drawn by EnvRenderer
        """
        points = np.array(self.waypoints).T[:, :2]
        e.render_closed_lines(points, color=(128, 0, 0), size=1)

    def render_local_plan(self, e):
        """
        update waypoints being drawn by EnvRenderer
        """
        if self.ref_path is not None:
            points = self.ref_path[:2].T
            e.render_lines(points, color=(0, 128, 0), size=2)

    def render_mpc_sol(self, e):
        """
        Callback to render the lookahead point.
        """
        if self.ox is not None and self.oy is not None:
            e.render_lines(np.array([self.ox, self.oy]).T, color=(0, 0, 128), size=2)

    def plan(self, states, waypoints=None):
        """
        Planner plan function overload for Pure Pursuit, returns acutation based on current state

        Args:
            pose_x (float): current vehicle x position
            pose_y (float): current vehicle y position
            pose_theta (float): current vehicle heading angle
            lookahead_distance (float): lookahead distance to find next waypoint to track
            waypoints (numpy.ndarray [N x 4], optional): list of dynamic waypoints to track, columns are [x, y, velocity, heading]

        Returns:
            speed (float): commanded vehicle longitudinal velocity
            steering_angle (float):  commanded vehicle steering angle
        """
        if states["pose_theta"] > np.pi:
            states["pose_theta"] = (-2 * np.pi) + states["pose_theta"]
        elif states["pose_theta"] < -np.pi:
            states["pose_theta"] = (2 * np.pi) + states["pose_theta"]

        self.initial_inputs[0].append(self.last_accl)
        self.initial_inputs[1].append(states["delta"])
        self.initial_outputs[0].append(states["pose_x"])
        self.initial_outputs[1].append(states["pose_y"])
        self.initial_outputs[2].append(states["linear_vel_x"])
        self.initial_outputs[3].append(states["pose_theta"])

        if states["linear_vel_x"] < 0.3:
            svel, accl = 0.0, self.config.MAX_ACCEL
            mpc_ref_path_x = mpc_ref_path_y = mpc_ref_path_v = mpc_ref_path_yaw = mpc_pred_x = mpc_pred_y = None
        elif len(self.initial_inputs[0]) == self.config.T_INI and len(self.initial_outputs[0]) == self.config.T_INI:
            if waypoints is not None:
                if waypoints.shape[1] < 3 or len(waypoints.shape) != 2:
                    raise ValueError("Waypoints needs to be a (Nxm), m >= 3, numpy array!")
                self.waypoints = waypoints
            else:
                if self.waypoints is None:
                    raise ValueError(
                        "Please set waypoints to track during planner instantiation or when calling plan()"
                    )
            vehicle_state = State(
                x=states["pose_x"],
                y=states["pose_y"],
                delta=states["delta"],
                v=states["linear_vel_x"],
                yaw=states["pose_theta"],
                yawrate=states["ang_vel_z"],
                beta=states["beta"],
            )

            (
                accl,
                svel,
                mpc_ref_path_x,
                mpc_ref_path_y,
                mpc_ref_path_v,
                mpc_ref_path_yaw,
                mpc_pred_x,
                mpc_pred_y,
                mpc_ox,
                mpc_oy,
            ) = self.MPC_Control_kinematic(vehicle_state, self.waypoints, self.initial_inputs, self.initial_outputs)
        else:
            svel, accl = 0.0, 0.0
            mpc_ref_path_x = mpc_ref_path_y = mpc_ref_path_v = mpc_ref_path_yaw = mpc_pred_x = mpc_pred_y = None

        self.last_accl = accl
        return svel, accl, mpc_ref_path_x, mpc_ref_path_y, mpc_ref_path_v, mpc_ref_path_yaw, mpc_pred_x, mpc_pred_y

    def calc_ref_trajectory_kinematic(self, state, cx, cy, cyaw, sp):
        """
        calc referent trajectory ref_traj in T steps: [x, y, v, yaw]
        using the current velocity, calc the T points along the reference path
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param sp: speed profile
        :dl: distance step
        :pind: Setpoint Index
        :return: reference trajectory ref_traj, reference steering angle
        """

        # Create placeholder Arrays for the reference trajectory for T steps
        ref_traj = np.zeros((self.config.NXK, self.config.TK + 1))
        ncourse = len(cx)

        # Normalize yaw angles to the range [-pi, pi]
        cyaw[cyaw > np.pi] -= 2 * np.pi
        cyaw[cyaw < -np.pi] += 2 * np.pi

        # Find nearest index/setpoint from where the trajectories are calculated
        _, _, _, ind = nearest_point(np.array([state.x, state.y]), np.array([cx, cy]).T)

        # Load the initial parameters from the setpoint into the trajectory
        ref_traj[0, 0] = cx[ind]
        ref_traj[1, 0] = cy[ind]
        ref_traj[2, 0] = sp[ind]
        ref_traj[3, 0] = cyaw[ind]

        # based on current velocity, distance traveled on the ref line between time steps
        travel = abs(state.v) * self.config.DTK * 2.0
        dind = travel / self.config.DLK
        ind_list = int(ind) + np.insert(
            np.cumsum(np.repeat(dind, self.config.TK)), 0, 0
        ).astype(int)
        ind_list[ind_list >= ncourse] -= ncourse
        ref_traj[0, :] = cx[ind_list]
        ref_traj[1, :] = cy[ind_list]
        ref_traj[2, :] = sp[ind_list]
        # cyaw[cyaw - state.yaw > 4.5] = np.abs(
        #    cyaw[cyaw - state.yaw > 4.5] - (2 * np.pi)
        # )
        # cyaw[cyaw - state.yaw < -4.5] = np.abs(
        #    cyaw[cyaw - state.yaw < -4.5] + (2 * np.pi)
        # )
        ref_traj[3, :] = cyaw[ind_list]

        return ref_traj

    def predict_motion_kinematic(self, x0, oa, od, xref):
        path_predict = xref * 0.0
        for i, _ in enumerate(x0):
            path_predict[i, 0] = x0[i]

        state = State(x=x0[0], y=x0[1], yaw=x0[3], v=x0[2])
        for ai, di, i in zip(oa, od, range(1, self.config.TK + 1)):
            state = self.update_state_kinematic(state, ai, di)
            path_predict[0, i] = state.x
            path_predict[1, i] = state.y
            path_predict[2, i] = state.v
            path_predict[3, i] = state.yaw

        return path_predict

    def update_state_kinematic(self, state, a, delta):
        # input check
        if delta >= self.config.MAX_STEER:
            delta = self.config.MAX_STEER
        elif delta <= -self.config.MAX_STEER:
            delta = -self.config.MAX_STEER

        state.x = state.x + state.v * math.cos(state.yaw) * self.config.DTK
        state.y = state.y + state.v * math.sin(state.yaw) * self.config.DTK
        state.yaw = (
                state.yaw + (state.v / self.config.WB) * math.tan(delta) * self.config.DTK
        )
        state.v = state.v + a * self.config.DTK

        if state.v > self.config.MAX_SPEED:
            state.v = self.config.MAX_SPEED
        elif state.v < self.config.MIN_SPEED:
            state.v = self.config.MIN_SPEED

        return state

    def get_kinematic_model_matrix(self, v, phi, delta):
        """
        Calc linear and discrete time dynamic model-> Explicit discrete time-invariant
        Linear System: Xdot = Ax +Bu + C
        State vector: x=[x, y, v, yaw]
        :param v: speed
        :param phi: heading angle of the vehicle
        :param delta: steering angle: delta_bar
        :return: A, B, C
        """

        # State (or system) matrix A, 4x4
        A = np.zeros((self.config.NXK, self.config.NXK))
        A[0, 0] = 1.0
        A[1, 1] = 1.0
        A[2, 2] = 1.0
        A[3, 3] = 1.0
        A[0, 2] = self.config.DTK * math.cos(phi)
        A[0, 3] = -self.config.DTK * v * math.sin(phi)
        A[1, 2] = self.config.DTK * math.sin(phi)
        A[1, 3] = self.config.DTK * v * math.cos(phi)
        A[2, 3] = self.config.DTK * math.tan(delta) / self.config.WB

        # Input Matrix B; 4x2
        B = np.zeros((self.config.NXK, self.config.NU))
        B[2, 0] = self.config.DTK
        B[3, 1] = self.config.DTK * v / (self.config.WB * math.cos(delta) ** 2)

        C = np.zeros(self.config.NXK)
        C[0] = self.config.DTK * v * math.sin(phi) * phi
        C[1] = -self.config.DTK * v * math.cos(phi) * phi
        C[3] = -self.config.DTK * v * delta / (self.config.WB * math.cos(delta) ** 2)

        return A, B, C

    def get_nparray_from_matrix(self, x):
        return np.array(x).flatten()

    def mpc_prob_init_kinematic(self):
        """
        Create MPC quadratic optimization problem using cvxpy, solver: OSQP
        Will be solved every iteration for control.
        More MPC problem information here: https://osqp.org/docs/examples/mpc.html

        xref: reference trajectory (desired trajectory: [x, y, v, yaw])
        path_predict: predicted states in T steps
        x0: initial state
        dref: reference steer angle
        :return: optimal acceleration and steering strateg
        """
        # DeePC Read data matrix
        # data_matrix = self.read_data(self.config.FILEPATH)
        # DeePC Create input and output trajectory matrices from data matrix
        # self.input_matrix, self.output_matrix = self.make_input_output_matrices(data_matrix, self.config.T_INI, self.config.TK)
        # DeePC Normalize initial positions to always be [0, 0]
        self.data.output_matrix = self.normalize_positions(self.data.output_matrix)
        # DeePC Normalize initial yaw to always be 0
        self.data.output_matrix = self.normalize_heading_angle(self.data.output_matrix)

        if self.config.SAMPLING == "leverage":
            self.data.input_matrix, self.data.output_matrix = self.deterministic_leverage_score_sampling(deepcopy(self.data.input_matrix), deepcopy(self.data.output_matrix), self.config.NUM_TRAJ)
        elif self.config.SAMPLING == "random":
            self.input_matrix, self.output_matrix = self.random_sampling(self.data.input_matrix, self.data.output_matrix, self.config.NUM_TRAJ)

        # self.number_of_trajectories = self.input_matrix.shape[1]
        self.number_of_trajectories = self.config.NUM_TRAJ

        # DeePC Divide trajectory matrices into past and future
        self.input_matrix_past = self.data.input_matrix[:self.config.T_INI * self.config.NU]
        self.input_matrix_future = self.data.input_matrix[self.config.T_INI * self.config.NU:]
        self.output_matrix_past = self.data.output_matrix[:self.config.T_INI * self.config.NXK]
        self.output_matrix_future = self.data.output_matrix[self.config.T_INI * self.config.NXK:]

        self.SPC_predictor = self.output_matrix_future @ np.linalg.pinv(
            np.concat((self.input_matrix_past, self.output_matrix_past, self.input_matrix_future)))

        # Initialize and create vectors for the optimization problem
        self.xk = cvxpy.Variable(
            (self.config.NXK, self.config.TK + 1)
        )  # Vehicle State Vector
        self.uk = cvxpy.Variable(
            (self.config.NU, self.config.TK)
        )  # Control Input vector
        self.g = cvxpy.Variable(self.number_of_trajectories, )  # DeePC g
        self.sigma_y = cvxpy.Variable((self.config.NXK, self.config.T_INI))  # DeePCslack variable
        self.sigma_u = cvxpy.Variable((self.config.NU, self.config.T_INI))  # DeePCslack variable
        objective = 0.0  # Objective value of the optimization problem, set to zero
        constraints = []  # Create constraints array

        # DeePC Initialize contextual matrices
        self.contextual_input_matrix_past = cvxpy.Parameter((self.config.T_INI * self.config.NU, self.config.NUM_TRAJ))
        self.contextual_input_matrix_past.value = np.zeros((self.config.T_INI * self.config.NU, self.config.NUM_TRAJ))
        self.contextual_input_matrix_future = cvxpy.Parameter((self.config.TK * self.config.NU, self.config.NUM_TRAJ))
        self.contextual_input_matrix_future.value = np.zeros((self.config.TK * self.config.NU, self.config.NUM_TRAJ))
        self.contextual_output_matrix_past = cvxpy.Parameter(
            (self.config.T_INI * self.config.NXK, self.config.NUM_TRAJ))
        self.contextual_output_matrix_past.value = np.zeros((self.config.T_INI * self.config.NXK, self.config.NUM_TRAJ))
        self.contextual_output_matrix_future = cvxpy.Parameter((self.config.TK * self.config.NXK, self.config.NUM_TRAJ))
        self.contextual_output_matrix_future.value = np.zeros((self.config.TK * self.config.NXK, self.config.NUM_TRAJ))

        # DeePC Initialize initial inputs
        self.initial_inputs_k = cvxpy.Parameter((self.config.NU, self.config.T_INI))
        self.initial_inputs_k.value = np.zeros((self.config.NU, self.config.T_INI))

        # DeePC Initialize initial outputs
        self.initial_outputs_k = cvxpy.Parameter((self.config.NXK, self.config.T_INI))
        self.initial_outputs_k.value = np.zeros((self.config.NXK, self.config.T_INI))

        # Initialize reference vectors
        self.x0k = cvxpy.Parameter((self.config.NXK,))
        self.x0k.value = np.zeros((self.config.NXK,))

        # Initialize reference trajectory parameter
        self.ref_traj_k = cvxpy.Parameter((self.config.NXK, self.config.TK + 1))
        self.ref_traj_k.value = np.zeros((self.config.NXK, self.config.TK + 1))

        # Initializes block diagonal form of R = [R, R, ..., R] (NU*T, NU*T)
        R_block = block_diag(tuple([self.config.R_K] * self.config.TK))

        # Initializes block diagonal form of Rd = [Rd, ..., Rd] (NU*(T-1), NU*(T-1))
        Rd_block = block_diag(tuple([self.config.R_DK] * (self.config.TK - 1)))

        # Initializes block diagonal form of Q = [Q, Q, ..., Qf] (NX*T, NX*T)
        Q_block = [self.config.Q_K] * (self.config.TK)
        Q_block.append(self.config.Q_FK)
        Q_block = block_diag(tuple(Q_block))

        # DeePC Initialize regularization weight
        lambda_g = self.config.LAMBDA_G

        # DeeCP Initialize slack weight
        lambda_sigma_y = self.config.LAMBDA_SIGMA
        lambda_sigma_u = self.config.LAMBDA_SIGMA

        # Formulate and create the finite-horizon optimal control problem (objective function)
        # The FTOCP has the horizon of T timesteps

        # Objective 1: Influence of the control inputs: Inputs u multiplied by the penalty R
        objective += cvxpy.quad_form(cvxpy.vec(self.uk), R_block)

        # Objective 2: Deviation of the vehicle from the reference trajectory weighted by Q, including final Timestep T weighted by Qf
        objective += cvxpy.quad_form(cvxpy.vec(self.xk - self.ref_traj_k), Q_block)

        # Objective 3: Difference from one control input to the next control input weighted by Rd
        objective += cvxpy.quad_form(cvxpy.vec(cvxpy.diff(self.uk, axis=1)), Rd_block)

        # Objective 4: Regularize g
        objective += lambda_g * cvxpy.quad_form(self.g, np.diag(np.ones(self.number_of_trajectories))) * self.config.NUM_TRAJ
        # objective += lambda_g*cvxpy.norm1(self.g)

        # Objective 5: Penalize slack
        objective += lambda_sigma_y * cvxpy.quad_form(cvxpy.vec(self.sigma_y),
                                                      np.diag(np.ones(self.config.NXK * self.config.T_INI)))
        objective += lambda_sigma_u * cvxpy.quad_form(cvxpy.vec(self.sigma_u),
                                                      np.diag(np.ones(self.config.NU * self.config.T_INI)))

        # Constraints 1: Calculate the future vehicle behavior/states based on the vehicle dynamics model matrices
        # Evaluate vehicle Dynamics for next T timesteps
        A_block = []
        B_block = []
        C_block = []
        # init path to zeros
        path_predict = np.zeros((self.config.NXK, self.config.TK + 1))
        for t in range(self.config.TK):
            A, B, C = self.get_kinematic_model_matrix(
                path_predict[2, t], path_predict[3, t], 0.0
            )
            A_block.append(A)
            B_block.append(B)
            C_block.extend(C)

        A_block = block_diag(tuple(A_block))
        B_block = block_diag(tuple(B_block))
        C_block = np.array(C_block)

        # [AA] Sparse matrix to CVX parameter for proper stuffing
        # Reference: https://github.com/cvxpy/cvxpy/issues/1159#issuecomment-718925710
        m, n = A_block.shape
        self.Annz_k = cvxpy.Parameter(A_block.nnz)
        data = np.ones(self.Annz_k.size)
        rows = A_block.row * n + A_block.col
        cols = np.arange(self.Annz_k.size)
        Indexer = csc_matrix((data, (rows, cols)), shape=(m * n, self.Annz_k.size))

        # Setting sparse matrix data
        self.Annz_k.value = A_block.data

        # Now we use this sparse version instead of the old A_ block matrix
        self.Ak_ = cvxpy.reshape(Indexer @ self.Annz_k, (m, n), order="C")

        # Same as A
        m, n = B_block.shape
        self.Bnnz_k = cvxpy.Parameter(B_block.nnz)
        data = np.ones(self.Bnnz_k.size)
        rows = B_block.row * n + B_block.col
        cols = np.arange(self.Bnnz_k.size)
        Indexer = csc_matrix((data, (rows, cols)), shape=(m * n, self.Bnnz_k.size))
        self.Bk_ = cvxpy.reshape(Indexer @ self.Bnnz_k, (m, n), order="C")
        self.Bnnz_k.value = B_block.data

        # No need for sparse matrices for C as most values are parameters
        self.Ck_ = cvxpy.Parameter(C_block.shape)
        self.Ck_.value = C_block
        # Add dynamics constraints to the optimization problem
        '''
        # Model Predictive Control
        constraints += [
            cvxpy.vec(self.xk[:, 1:])
            == self.Ak_ @ cvxpy.vec(self.xk[:, :-1])
            + self.Bk_ @ cvxpy.vec(self.uk)
            + (self.Ck_)
        ]
        #'''
        '''
        # Subspace Predictive Control
        constraints += [cvxpy.vec(self.xk[:, 1:]).reshape((-1, 1)) == self.SPC_predictor @ cvxpy.vstack((cvxpy.vec(self.initial_inputs_k).reshape((-1, 1)), cvxpy.vec(self.initial_outputs_k).reshape((-1, 1)), cvxpy.vec(self.uk).reshape((-1, 1))))]
        '''
        # '''
        # Data-enabled Predictive Control
        constraints += [
            self.contextual_input_matrix_past @ self.g == cvxpy.vec(self.initial_inputs_k) + cvxpy.vec(self.sigma_u),
            self.contextual_output_matrix_past @ self.g == cvxpy.vec(self.initial_outputs_k) + cvxpy.vec(self.sigma_y),
            self.contextual_input_matrix_future @ self.g == cvxpy.vec(self.uk),
            self.contextual_output_matrix_future @ self.g == cvxpy.vec(self.xk[:, 1:])
        ]
        # '''

        # Slack variable
        # constraints += [cvxpy.vec(self.sigma_y) >= 0]

        constraints += [
            cvxpy.abs(cvxpy.diff(self.uk[1, :]))
            <= self.config.MAX_DSTEER * self.config.DTK
        ]

        # Create the constraints (upper and lower bounds of states and inputs) for the optimization problem
        constraints += [self.xk[:, 0] == self.x0k]  # initial condition
        constraints += [self.xk[2, :] <= self.config.MAX_SPEED]
        constraints += [self.xk[2, :] >= self.config.MIN_SPEED]
        constraints += [cvxpy.abs(self.uk[0, :]) <= self.config.MAX_ACCEL]
        constraints += [cvxpy.abs(self.uk[1, :]) <= self.config.MAX_STEER]

        # Create the optimization problem in CVXPY and setup the woR_Kspace
        # Optimization goal: minimize the objective function
        self.MPC_prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)

    def mpc_prob_solve_kinematic(self, ref_traj, path_predict, x0, initial_inputs, initial_outputs):
        # CHANGED: x0, path_predict and ref_traj are being transformed into the frame of reference of the ego vehicle
        x0_normalized = [np.float32(0.0), np.float32(0.0), x0[2], np.float32(0.0)]
        # self.x0k.value = x0
        self.x0k.value = x0_normalized
        path_predict = self.normalize_trajectory(path_predict, x0)
        initial_inputs = np.array(initial_inputs)
        initial_outputs_normalized = self.normalize_trajectory(initial_outputs, x0)

        # normalize trajectory
        ref_traj_normalized = self.normalize_trajectory(ref_traj, x0)
        # self.ref_traj_k.value = ref_traj
        self.ref_traj_k.value = ref_traj_normalized

        self.initial_inputs_k.value = np.array(initial_inputs)
        self.initial_outputs_k.value = initial_outputs_normalized

        if self.config.SAMPLING == "contextual":
            #distances = dp.compute_state_space_distance(np.concatenate((np.matrix.flatten(initial_outputs_normalized, order='F'), np.matrix.flatten(ref_traj_normalized[:,1:], order='F'))), np.vstack((self.output_matrix_past, self.output_matrix_future)))
            #distances = dp.calculate_velocity_distance(deepcopy(np.matrix.flatten(initial_outputs_normalized, order='F')), deepcopy(self.output_matrix_past))
            distances = dp.compute_state_space_distance(np.concatenate((np.matrix.flatten(initial_inputs,
                                                                                          order='F'),
                                                                        np.matrix.flatten(initial_outputs_normalized,
                                                                                          order='F'))),
                                                        np.vstack((self.input_matrix_past, self.output_matrix_past)))

            # select the trajectories most "similar" to the test trajectory
            selected_indices = np.argsort(distances)[:self.config.NUM_TRAJ]  # Indices of the N closest trajectories
            selected_indices = np.sort(selected_indices)
            #print(selected_indices)
            self.contextual_input_matrix_past.value = deepcopy(self.input_matrix_past[:, selected_indices])
            self.contextual_input_matrix_future.value = deepcopy(self.input_matrix_future[:, selected_indices])
            self.contextual_output_matrix_past.value = deepcopy(self.output_matrix_past[:, selected_indices])
            self.contextual_output_matrix_future.value = deepcopy(self.output_matrix_future[:, selected_indices])
        else:
            self.contextual_input_matrix_past.value = deepcopy(self.input_matrix_past)
            self.contextual_input_matrix_future.value = deepcopy(self.input_matrix_future)
            self.contextual_output_matrix_past.value = deepcopy(self.output_matrix_past)
            self.contextual_output_matrix_future.value = deepcopy(self.output_matrix_future)

        #print(self.contextual_input_matrix_past.value.shape)

        A_block = []
        B_block = []
        C_block = []
        for t in range(self.config.TK):
            A, B, C = self.get_kinematic_model_matrix(
                path_predict[2, t], path_predict[3, t], 0.0
            )
            A_block.append(A)
            B_block.append(B)
            C_block.extend(C)

        A_block = block_diag(tuple(A_block))
        B_block = block_diag(tuple(B_block))
        C_block = np.array(C_block)

        self.Annz_k.value = A_block.data
        self.Bnnz_k.value = B_block.data
        self.Ck_.value = C_block

        # Solve the optimization problem in CVXPY
        # Solver selections: cvxpy.OSQP; cvxpy.GUROBI
        self.MPC_prob.solve(solver=cvxpy.OSQP, verbose=self.config.VERBOSE, warm_start=True)

        if (
                self.MPC_prob.status == cvxpy.OPTIMAL
                or self.MPC_prob.status == cvxpy.OPTIMAL_INACCURATE
        ):
            # ox = self.get_nparray_from_matrix(self.xk.value[0, :])
            # oy = self.get_nparray_from_matrix(self.xk.value[1, :])
            # ov = self.get_nparray_from_matrix(self.xk.value[2, :])
            # oyaw = self.get_nparray_from_matrix(self.xk.value[3, :])
            # oa = self.get_nparray_from_matrix(self.uk.value[0, :])
            # odelta = self.get_nparray_from_matrix(self.uk.value[1, :])

            ox_normalized = self.get_nparray_from_matrix(self.xk.value[0, :])
            oy_normalized = self.get_nparray_from_matrix(self.xk.value[1, :])
            ov_normalized = self.get_nparray_from_matrix(self.xk.value[2, :])
            oyaw_normalized = self.get_nparray_from_matrix(self.xk.value[3, :])
            oa = self.get_nparray_from_matrix(self.uk.value[0, :])
            odelta = self.get_nparray_from_matrix(self.uk.value[1, :])
            og = self.get_nparray_from_matrix(self.g.value)
            ooutput_matrix_past = self.get_nparray_from_matrix(self.contextual_output_matrix_past.value)
            ooutput_matrix_past = ooutput_matrix_past.reshape(self.config.T_INI * self.config.NXK, self.config.NUM_TRAJ)
            ooutput_matrix_future = self.get_nparray_from_matrix(self.contextual_output_matrix_future.value)
            ooutput_matrix_future = ooutput_matrix_future.reshape(self.config.TK * self.config.NXK,
                                                                  self.config.NUM_TRAJ)
            ooutput_matrix = np.concatenate((ooutput_matrix_past, ooutput_matrix_future), axis=0)
            predicted_outputs = np.concatenate((ox_normalized, oy_normalized, ov_normalized, oyaw_normalized))
            predicted_outputs = predicted_outputs.reshape(self.config.TK + 1, 4, order='F')

            [ox, oy, ov, oyaw] = self.denormalize_trajectory(
                [ox_normalized, oy_normalized, ov_normalized, oyaw_normalized], x0)

            self.initial_outputs_plot = initial_outputs_normalized
            self.reference_trajectory_plot = ref_traj_normalized
            self.predicted_outputs_plot = predicted_outputs
            self.g_plot = og
            self.output_matrix_plot = ooutput_matrix

            if self.config.DEBUG:
                # dp.plot_output_matrix(ooutput_matrix)
                self.plot_plan(np.array(initial_outputs_normalized), ref_traj_normalized, predicted_outputs, og,
                               ooutput_matrix)
                plt.show(block=False)
                plt.pause(0.01)
                plt.clf()

        else:
            print("Error: Cannot solve mpc..")
            self.MPC_prob.solve(solver=cvxpy.OSQP, verbose=True, warm_start=True)
            oa, odelta, ox, oy, oyaw, ov = None, None, None, None, None, None
            output_matrix = np.concatenate(
                (self.contextual_output_matrix_past.value, self.contextual_output_matrix_future.value), axis=0)
            print(output_matrix.shape)
            self.plot_plan(np.array(initial_outputs_normalized), ref_traj_normalized, np.array(0),
                           np.ones(self.config.NUM_TRAJ),
                           output_matrix)
            plt.show()

        return oa, odelta, ox, oy, oyaw, ov

    # normalize trajectory
    def normalize_trajectory(self, trajectory, pose):
        # Extract origin and angle for normalization
        origin = np.array([pose[0], pose[1]])
        angle = pose[3]

        # Precompute rotation matrix for efficiency
        cos_angle = np.cos(-angle)
        sin_angle = np.sin(-angle)
        rotation_matrix = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])

        # Normalize position data (x, y) with translation and rotation
        positions = np.array([trajectory[0], trajectory[1]])  # shape: (2, n)
        positions -= origin[:, None]  # Translate positions to origin
        positions = rotation_matrix @ positions  # Apply rotation

        # Normalize the rest of the trajectory data
        angles = trajectory[3] - angle
        for i in range(len(angles)):
            if angles[i] > np.pi:
                angles[i] = -2 * np.pi + angles[i]
            elif angles[i] < -np.pi:
                angles[i] = 2 * np.pi + angles[i]

        # Return the normalized trajectory
        return np.array([positions[0], positions[1], trajectory[2], angles])

    # reverse normalization
    def denormalize_trajectory(self, trajectory, pose):
        # Extract origin and angle for normalization
        origin = np.array([pose[0], pose[1]])
        angle = pose[3]

        # Precompute rotation matrix for efficiency
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        rotation_matrix = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])

        # Normalize position data (x, y) with translation and rotation
        positions = np.array([trajectory[0], trajectory[1]])  # shape: (2, n)
        positions = rotation_matrix @ positions  # Apply rotation
        positions += origin[:, None]  # Translate positions to origin

        # Normalize the rest of the trajectory data
        angles = trajectory[3] + angle

        # Return the normalized trajectory
        return np.array([positions[0], positions[1], trajectory[2], angles])

    def linear_mpc_control_kinematic(self, ref_path, x0, oa, od, initial_inputs, initial_outputs):
        """
        MPC contorl with updating operational point iteraitvely
        :param ref_path: reference trajectory in T steps
        :param x0: initial state vector
        :param a_old: acceleration of T steps of last time
        :param delta_old: delta of T steps of last time
        :return: acceleration and delta strategy based on current information
        """

        if oa is None or od is None:
            oa = [0.0] * self.config.TK
            od = [0.0] * self.config.TK

        # Call the Motion Prediction function: Predict the vehicle motion for x-steps
        path_predict = self.predict_motion_kinematic(x0, oa, od, ref_path)
        poa, pod = oa[:], od[:]

        # Run the MPC optimization: Create and solve the optimization problem
        mpc_a, mpc_delta, mpc_x, mpc_y, mpc_yaw, mpc_v = self.mpc_prob_solve_kinematic(
            ref_path, path_predict, x0, initial_inputs, initial_outputs
        )

        return mpc_a, mpc_delta, mpc_x, mpc_y, mpc_yaw, mpc_v, path_predict

    def MPC_Control_kinematic(self, vehicle_state, path, initial_inputs, initial_outputs):
        # Extract information about the trajectory that needs to be followed
        cx = path[0]  # Trajectory x-Position
        cy = path[1]  # Trajectory y-Position
        cyaw = path[2]  # Trajectory Heading angle
        sp = path[3]  # Trajectory Velocity

        # Calculate the next reference trajectory for the next T steps:: [x, y, v, yaw]
        self.ref_path = self.calc_ref_trajectory_kinematic(
            vehicle_state, cx, cy, cyaw, sp
        )
        # Create state vector based on current vehicle state: x-position, y-position,  velocity, heading
        x0 = [vehicle_state.x, vehicle_state.y, vehicle_state.v, vehicle_state.yaw]

        # Solve the Linear MPC Control problem
        (
            self.oa,
            self.odelta_v,
            self.ox,
            self.oy,
            oyaw,
            ov,
            state_predict,
        ) = self.linear_mpc_control_kinematic(self.ref_path, x0, self.oa, self.odelta_v, initial_inputs,
                                              initial_outputs)

        if self.odelta_v is not None:
            di, ai = self.odelta_v[0], self.oa[0]

        accl_output = self.oa[0]
        sv_output = (self.odelta_v[0] - vehicle_state.delta) / self.config.DTK
        # sv_output = self.odelta_v[0]

        if self.debug:
            plt.cla()
            plt.axis(
                [
                    vehicle_state.x - 6,
                    vehicle_state.x + 4.5,
                    vehicle_state.y - 2.5,
                    vehicle_state.y + 2.5,
                ]
            )
            plt.plot(
                cx,
                cy,
                linestyle="solid",
                linewidth=2,
                color="#005293",
                label="Raceline",
            )
            plt.plot(
                vehicle_state.x,
                vehicle_state.y,
                maR_Ker="o",
                maR_Kersize=10,
                color="red",
                label="CoG",
            )
            plt.scatter(
                self.ref_path[0],
                self.ref_path[1],
                maR_Ker="x",
                linewidth=4,
                color="purple",
                label="MPC Input: Ref. Trajectory for T steps",
            )
            plt.scatter(
                self.ox,
                self.oy,
                maR_Ker="o",
                linewidth=4,
                color="green",
                label="MPC Output: Trajectory for T steps",
            )
            plt.legend()
            plt.pause(0.000001)
            plt.axis("equal")

        return (
            accl_output,
            sv_output,
            self.ref_path[0],
            self.ref_path[1],
            self.ref_path[2],
            self.ref_path[3],
            state_predict[0],
            state_predict[1],
            self.ox,
            self.oy,
        )

    def read_data(self, filename):

        # Initialize variables to store parameter value and data matrix
        sample_time = None
        data_matrix = []

        # Open the CSV file
        with open(filename, 'r') as csvfile:
            csvreader = csv.reader(csvfile, delimiter=' ')

            # Read the first row to get the parameter value
            # sample_time = next(csvreader)[0]

            # Iterate over the remaining rows and append them to the data matrix
            for row in csvreader:
                data_matrix.append(row)

            data_matrix = np.array(data_matrix)

        return data_matrix

    def make_input_output_matrices(self, data_matrix, estimation_horizon, prediction_horizon):
        # parameters
        number_of_inputs = 2
        number_of_outputs = 4

        # split data into inputs and outputs
        input_matrix = data_matrix[:, :number_of_inputs]
        output_matrix = data_matrix[:, number_of_inputs:]

        subtrajectory_length = estimation_horizon + prediction_horizon

        input_hankel_matrix = self.make_hankel_matrix(input_matrix, subtrajectory_length)
        output_hankel_matrix = self.make_hankel_matrix(output_matrix, subtrajectory_length)

        return input_hankel_matrix, output_hankel_matrix

    def make_hankel_matrix(self, trajectory, subtrajectory_length):
        # Define parameters
        trajectory_length = trajectory.shape[0]  # Length of long trajectory
        number_of_values_per_timestep = trajectory.shape[
            1]  # number of values per timestep, e.g. number of inputs and outputs
        number_of_subtrajectories = trajectory_length - subtrajectory_length + 1

        # Create an empty matrix to hold subtrajectories
        hankel_matrix = np.zeros((subtrajectory_length * number_of_values_per_timestep, number_of_subtrajectories))

        for i in range(number_of_subtrajectories):
            hankel_matrix[:, i] = trajectory[i:i + subtrajectory_length, :].flatten('C')

        return hankel_matrix

    def normalize_positions(self, output_matrix):
        number_of_trajectories = output_matrix.shape[1]

        for i in range(number_of_trajectories):
            trajectory = output_matrix[:, i]
            # print("before")
            # print(trajectory)
            reference_x_position = copy.copy(trajectory[16])
            reference_y_position = copy.copy(trajectory[17])

            for j in range(int(len(trajectory) / 4)):
                trajectory[j * 4] = trajectory[j * 4] - reference_x_position
                trajectory[j * 4 + 1] = trajectory[j * 4 + 1] - reference_y_position
            # print("after")
            # print(trajectory)

        return output_matrix

    def normalize_heading_angle(self, output_matrix):
        number_of_trajectories = output_matrix.shape[1]
        # fig, ax = plt.subplots()

        for i in range(number_of_trajectories):
            trajectory = output_matrix[:, i]
            # print("before")
            # print(output_matrix[:,i])
            # ax.plot(trajectory[0::4], trajectory[1::4],label="before")
            # plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
            # print("before")
            # print(trajectory)
            # reference_heading_angle = copy.copy(trajectory[19])
            reference_heading_angle = copy.copy(trajectory[19])
            reference_x_position = copy.copy(trajectory[16])
            reference_y_position = copy.copy(trajectory[17])

            for j in range(int(len(trajectory) / 4)):
                x_position = copy.copy(trajectory[j * 4])
                y_position = copy.copy(trajectory[j * 4 + 1])
                # rotate around origin by heading angle
                trajectory[j * 4] = (x_position - reference_x_position) * np.cos(-reference_heading_angle) - (
                            y_position - reference_y_position) * np.sin(-reference_heading_angle) + reference_x_position
                trajectory[j * 4 + 1] = (y_position - reference_y_position) * np.cos(-reference_heading_angle) + (
                            x_position - reference_x_position) * np.sin(-reference_heading_angle) + reference_y_position
                # normalize heading angle
                new_heading = (trajectory[j * 4 + 3] - reference_heading_angle)
                if new_heading > np.pi:
                    trajectory[j * 4 + 3] = -2 * np.pi + new_heading
                    # trajectory[j*4+3] = -(new_heading%np.pi)
                elif new_heading < -np.pi:
                    trajectory[j * 4 + 3] = 2 * np.pi + new_heading
                else:
                    trajectory[j * 4 + 3] = new_heading
            # print("after")
            # print(output_matrix[:,i])
            # ax.plot(trajectory[0::4], trajectory[1::4], label="after")
            # plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
            # print("after")
            # print(trajectory)
            # plt.legend(loc="upper left")
            # plt.show(block=False)
            # plt.pause(0.2)

            # plt.cla()

        return output_matrix

    def leverage_score_sampling(
            self,
            input_matrix: NDArray[np.float64],
            output_matrix: NDArray[np.float64],
            num_columns_to_sample: int
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform leverage score sampling to select a subset of columns from input_matrix and output_matrix
        based on leverage scores calculated from the output_matrix.

        Parameters:
            input_matrix (NDArray[np.float64]): The input matrix from which corresponding columns are sampled.
            output_matrix (NDArray[np.float64]): The output matrix used to calculate leverage scores for sampling.
            num_columns_to_sample (int): The number of columns to sample from the matrices.

        Returns:
            Tuple[NDArray[np.float64], NDArray[np.float64]]: Reduced input and output matrices with the same sampled columns.
        """
        # Check if both matrices have the same number of columns
        if input_matrix.shape[1] != output_matrix.shape[1]:
            raise ValueError("Input and output matrices must have the same number of columns.")

        # Check if num_columns_to_sample is valid
        if num_columns_to_sample > output_matrix.shape[1]:
            raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

        # Step 1: Compute leverage scores using SVD on the output_matrix
        U, s, Vt = np.linalg.svd(output_matrix, full_matrices=False)
        leverage_scores = np.sum(Vt ** 2, axis=0)  # Sum of squared rows of Vt for leverage scores

        # Step 2: Normalize leverage scores to form a probability distribution
        probabilities = leverage_scores / np.sum(leverage_scores)

        # Step 3: Sample indices based on leverage scores
        selected_indices = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False,
                                            p=probabilities)

        # Step 4: Select the same columns from both matrices based on sampled indices
        reduced_input_matrix = input_matrix[:, selected_indices]
        reduced_output_matrix = output_matrix[:, selected_indices]

        return reduced_input_matrix, reduced_output_matrix

    def deterministic_leverage_score_sampling(
            self,
            input_matrix: NDArray[np.float64],
            output_matrix: NDArray[np.float64],
            num_columns_to_sample: int
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform deterministic leverage score sampling by selecting the top columns based on leverage scores.

        Parameters:
            input_matrix (NDArray[np.float64]): The input matrix from which corresponding columns are sampled.
            output_matrix (NDArray[np.float64]): The output matrix used to calculate leverage scores for sampling.
            num_columns_to_sample (int): The number of columns to deterministically sample from the matrices.

        Returns:
            Tuple[NDArray[np.float64], NDArray[np.float64]]: Reduced input and output matrices with the top sampled columns.
        """
        # Check if both matrices have the same number of columns
        if input_matrix.shape[1] != output_matrix.shape[1]:
            raise ValueError("Input and output matrices must have the same number of columns.")

        if num_columns_to_sample > output_matrix.shape[1]:
            raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

        matrix = np.vstack([input_matrix, output_matrix])

        # Compute leverage scores using SVD on the output matrix
        U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
        leverage_scores = np.sum(Vt ** 2, axis=0)

        # Select the indices of the top columns by leverage score
        selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
        selected_indices = np.sort(selected_indices)
        #print(selected_indices)

        # Select the columns for both input_matrix and output_matrix
        reduced_input_matrix = input_matrix[:, selected_indices]
        reduced_output_matrix = output_matrix[:, selected_indices]

        return reduced_input_matrix, reduced_output_matrix

    def random_sampling(
            self,
            input_matrix: NDArray[np.float64],
            output_matrix: NDArray[np.float64],
            num_columns_to_sample: int
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform random sampling to select a subset of columns from input_matrix and output_matrix.

        Parameters:
            input_matrix (NDArray[np.float64]): The input matrix from which columns are randomly sampled.
            output_matrix (NDArray[np.float64]): The output matrix from which columns are randomly sampled.
            num_columns_to_sample (int): The number of columns to randomly sample from the matrices.

        Returns:
            Tuple[NDArray[np.float64], NDArray[np.float64]]: Reduced input and output matrices with the same randomly sampled columns.
        """
        # Check if both matrices have the same number of columns
        if input_matrix.shape[1] != output_matrix.shape[1]:
            raise ValueError("Input and output matrices must have the same number of columns.")

        if num_columns_to_sample > output_matrix.shape[1]:
            raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

        # Randomly select indices without leverage scores
        selected_indices = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False)

        # Select the same columns from both matrices
        reduced_input_matrix = input_matrix[:, selected_indices]
        reduced_output_matrix = output_matrix[:, selected_indices]

        return reduced_input_matrix, reduced_output_matrix

    def plot_plan(self, initial_outputs=None, reference_outputs=None, predicted_outputs=None, g=None,
                  output_matrix=None):
        """
        Efficiently plots training trajectories, initial outputs, reference outputs, and predicted outputs.
        Uses batch plotting for faster rendering and reuses existing plot if provided.
        """
        # Assign default values from instance variables if arguments are not provided
        # Reuse existing figure and axes if provided, otherwise create new ones
        fig, ax = plt.subplots(figsize=(10, 6))

        # Finalize plot with reduced redraw overhead
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_aspect('equal')  # More efficient than axis("equal")

        # Set fixed axis limits as requested
        ax.set_xlim([-3, 4])
        ax.set_ylim([-2, 2])

        plt.tight_layout()  # Improve spacing

        initial_outputs = initial_outputs if initial_outputs is not None else self.initial_outputs_plot
        reference_outputs = reference_outputs if reference_outputs is not None else self.reference_trajectory_plot
        predicted_outputs = predicted_outputs if predicted_outputs is not None else self.predicted_outputs_plot
        g = g if g is not None else self.g_plot
        output_matrix = output_matrix if output_matrix is not None else self.output_matrix_plot

        # Check if any input is None - fixed to avoid numpy truth value error
        if (initial_outputs is None or reference_outputs is None or
                predicted_outputs is None or g is None or output_matrix is None):
            return fig, ax  # Return None values to avoid errors


        # Precompute and normalize g values more efficiently
        g_plot = np.abs(g)
        max_g = np.max(g_plot) if g_plot.size > 0 else 0
        if max_g > 0:
            g_plot = g_plot / max_g

        arrow_scale = 0.2  # Adjust arrow size

        # Use LineCollection for batch plotting - only create if we have valid data
        if output_matrix.shape[1] > 0:
            # Pre-allocate arrays for better performance
            lines = []
            colors = []

            # Only process columns where g_plot > 0.0 to reduce unnecessary work
            valid_indices = np.where(g_plot > 0.0)[0]

            for idx in valid_indices:
                x_coords = output_matrix[0::4, idx]
                y_coords = -output_matrix[1::4, idx]
                segment = np.column_stack((x_coords, y_coords))
                lines.append(segment)
                colors.append((0.5, 0.5, 0.5, g_plot[idx]))  # Use g as alpha transparency

            # Add all training trajectories at once
            if lines:
                line_collection = LineCollection(lines, colors=colors, linewidths=0.8)
                ax.add_collection(line_collection)

        # Batch plotting for key trajectories
        ax.plot(initial_outputs[0, :], -initial_outputs[1, :], label="Initial Outputs", color="tab:green", linewidth=1.5)

        # Only plot predicted outputs if they exist
        has_predictions = predicted_outputs is not None and np.size(predicted_outputs) > 0
        if has_predictions:
            ax.plot(predicted_outputs[:, 0], -predicted_outputs[:, 1], label="Predicted Outputs", color="tab:purple",
                    linewidth=1.5)

        ax.plot(reference_outputs[0, :], -reference_outputs[1, :], label="Reference", color="black", linestyle="dashed",
                linewidth=1.5)

        # Vectorized quiver calls using NumPy operations
        def plot_quiver(x, y, angles, color):
            """Efficiently plot arrows in batch."""
            ax.quiver(
                x, y,
                np.cos(angles) * arrow_scale,
                np.sin(angles) * arrow_scale,
                angles='xy', scale_units='xy', scale=1, color=color
            )

        # Apply quiver plots only when data is available
        plot_quiver(initial_outputs[0, :], -initial_outputs[1, :], -initial_outputs[3, :], 'tab:green')
        plot_quiver(reference_outputs[0, :], -reference_outputs[1, :], -reference_outputs[3, :], 'black')

        if has_predictions:
            plot_quiver(predicted_outputs[:, 0], -predicted_outputs[:, 1], -predicted_outputs[:, 3], 'tab:purple')

        ax.legend(loc="upper left")
        fig.canvas.draw_idle()  # More efficient than full redraw

        return fig, ax  # Return figure and axes for potential further use

    def render_plan_in_pygame(self, screen, initial_outputs, reference_outputs, predicted_outputs, g, output_matrix):
        """
        Renders the DeePC planning visualization inside Pygame.
        """

        screen.fill((255, 255, 255))  # White screen

        if (initial_outputs is None or reference_outputs is None or
                predicted_outputs is None or g is None or output_matrix is None):
            pygame.display.update()
            return  # Exit the function early

        # Define colors
        GRAY = (200, 200, 200)
        GREEN = (0, 255, 0)
        PURPLE = (128, 0, 128)
        BLACK = (0, 0, 0)

        SCALE_FACTOR = 50  # Adjust scaling factor for visualization

        def world_to_screen(x, y):
            """ Convert world coordinates to Pygame screen coordinates. """
            return int(x * SCALE_FACTOR + self.config.PLOT_WINDOW_SIZE[0] // 2), int(self.config.PLOT_WINDOW_SIZE[1] // 2 - y * SCALE_FACTOR)

        def draw_arrow(screen, x, y, angle, color, scale=10):
            """ Draws an arrow at (x, y) pointing in the direction of angle. """
            tip_x = x + scale * np.cos(angle)
            tip_y = y - scale * np.sin(angle)
            pygame.draw.line(screen, color, (x, y), (tip_x, tip_y), 2)
            pygame.draw.polygon(screen, color, [(tip_x, tip_y),
                                                (tip_x - 5, tip_y - 5),
                                                (tip_x - 5, tip_y + 5)])

        # Normalize g for transparency scaling
        g_plot = np.abs(g)
        g_plot = g_plot / np.max(g_plot) if np.max(g_plot) > 0 else g_plot

        # Draw training trajectories
        for idx in range(output_matrix.shape[1]):
            if g_plot[idx] > 0.0:
                points = [world_to_screen(output_matrix[0::4, idx][i], output_matrix[1::4, idx][i])
                          for i in range(len(output_matrix[0::4, idx]))]
                pygame.draw.lines(screen, GRAY, False, points, 1)

        # Draw initial outputs
        initial_points = [world_to_screen(initial_outputs[0, i], initial_outputs[1, i])
                          for i in range(initial_outputs.shape[1])]
        pygame.draw.lines(screen, GREEN, False, initial_points, 2)

        # Draw reference trajectory
        reference_points = [world_to_screen(reference_outputs[0, i], reference_outputs[1, i])
                            for i in range(reference_outputs.shape[1])]
        pygame.draw.lines(screen, BLACK, False, reference_points, 2)

        # Draw predicted trajectory
        if predicted_outputs.any():
            predicted_points = [world_to_screen(predicted_outputs[i, 0], predicted_outputs[i, 1])
                                for i in range(predicted_outputs.shape[0])]
            pygame.draw.lines(screen, PURPLE, False, predicted_points, 2)

        # Draw heading arrows
        arrow_scale = 5
        for i in range(initial_outputs.shape[1]):
            x, y = world_to_screen(initial_outputs[0, i], initial_outputs[1, i])
            draw_arrow(screen, x, y, initial_outputs[3, i], GREEN, arrow_scale)

        for i in range(reference_outputs.shape[1]):
            x, y = world_to_screen(reference_outputs[0, i], reference_outputs[1, i])
            draw_arrow(screen, x, y, reference_outputs[3, i], BLACK, arrow_scale)

        if predicted_outputs.any():
            for i in range(predicted_outputs.shape[0]):
                x, y = world_to_screen(predicted_outputs[i, 0], predicted_outputs[i, 1])
                draw_arrow(screen, x, y, predicted_outputs[i, 3], PURPLE, arrow_scale)

        pygame.display.update()  # Refresh Pygame window