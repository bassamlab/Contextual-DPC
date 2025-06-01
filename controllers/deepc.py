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
from dataclasses import dataclass
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from controllers.configs import deepc_config_angle
import cvxpy
import numpy as np
import pygame
import controllers.data_processing as dp
from controllers.helpers import random_sampling, deterministic_leverage_score_sampling, normalize_heading_angle, \
    normalize_positions, denormalize_trajectory, normalize_trajectory, get_nparray_from_matrix, normalize_angle
from utils.utils import nearest_point
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix
from collections import deque


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    delta: float = 0.0
    v: float = 0.0
    yaw: float = 0.0
    yawrate: float = 0.0
    beta: float = 0.0


class DeePCPlanner:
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
        """
        Initializes an object with parameters, configuration, and data for managing
        and calculating vehicle dynamics, using a receding horizon approach for
        trajectory planning. Maintains reference points, current states, input/output
        history, and intermediate results required for model predictive control (MPC).

        Args:
            track: Track object containing the racing line and geometrical details
                   including x-coordinates, y-coordinates, yaws, and velocities.
            data: Arbitrary structure or object containing input or sensor data
                  required for various computations and path planning processes.
            config: Configuration object for controlling various model parameters,
                    including horizon and initialization details. Defaults to
                    `deepc_config_angle()`.
            params: ndarray containing physical or dynamic vehicle parameters such as
                    mass, wheelbase, and other quantities necessary for models and
                    calculations. Defaults to a predefined array of length 8.
            debug: Boolean flag enabling or disabling debug mode for additional
                   logging or diagnostic outputs. Defaults to `False`.
        """
        self.config = config

        self.mpc_acceleration = [0.0] * self.config.TK
        self.mpc_steering_angle = [0.0] * self.config.TK

        self.last_steering_angle = None
        self.waypoints = [
            track.raceline.xs,
            track.raceline.ys,
            track.raceline.yaws,
            track.raceline.vxs,
        ]
        self.data = data
        self.vehicle_params = params
        self.initial_inputs = [deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI)]
        self.initial_outputs = [deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI),
                                deque(maxlen=self.config.T_INI), deque(maxlen=self.config.T_INI)]
        self.last_acceleration = .0
        self.last_steering_vel = None
        self.ref_path = None
        self.mpc_x = None
        self.mpc_y = None
        self.debug = debug
        self.mpc_prob_init_kinematic()

        self.drawn_waypoints = []

    def plan(self, states, waypoints=None):
        """
        Plans the motion of the vehicle based on its current state and optional waypoints.

        The method computes the reference and predicted paths for the vehicle and provides the
        next velocity and acceleration actions required for the controller. If waypoints are
        provided, they are validated and used for planning. The process also involves handling
        vehicle pose adjustments to normalize theta within the range [-π, π]. If insufficient
        data is available or vehicle velocity is below a threshold, default values are used.

        Args:
            states (dict): Current state of the vehicle, including pose, velocity, and other
                kinematic parameters. Expected keys in the dictionary are:
                - "pose_x": Current x-coordinate of the vehicle.
                - "pose_y": Current y-coordinate of the vehicle.
                - "pose_theta": Current orientation (yaw) of the vehicle in radians.
                - "linear_vel_x": Longitudinal velocity of the vehicle.
                - "ang_vel_z": Angular velocity (yaw rate) of the vehicle.
                - "delta": Steering angle of the vehicle.
                - "beta": Slip angle of the vehicle.
            waypoints (np.ndarray, optional): A numpy array of shape (N, m), where N is the
                number of waypoints and m >= 3. Each waypoint should define a position (x, y, v).
                Defaults to None.

        Returns:
            tuple: Contains the following elements:
                - v_steering (float): Predicted steering velocity command.
                - acceleration (float): Predicted acceleration command.
                - mpc_ref_path_x (list or None): X-coordinates of the reference trajectory.
                - mpc_ref_path_y (list or None): Y-coordinates of the reference trajectory.
                - mpc_ref_path_v (list or None): Velocity profile of the reference trajectory.
                - mpc_ref_path_yaw (list or None): Yaw profile of the reference trajectory.
                - mpc_pred_x (list or None): Predicted X-coordinates from the model.
                - mpc_pred_y (list or None): Predicted Y-coordinates from the model.

        Raises:
            ValueError: If `waypoints` is provided but is not a (N, m) numpy array with m >= 3.
            ValueError: If `waypoints` are not set during planner instantiation or when `plan()`
                is called.
        """
        # Normalize yaw angle to always be in the range [-pi, pi]
        states["pose_theta"] = normalize_angle(states["pose_theta"])

        # Updating u_ini and y_ini arrays
        self.initial_inputs[0].append(self.last_acceleration)
        self.initial_inputs[1].append(states["delta"])

        self.initial_outputs[0].append(states["pose_x"])
        self.initial_outputs[1].append(states["pose_y"])
        self.initial_outputs[2].append(states["linear_vel_x"])
        self.initial_outputs[3].append(states["pose_theta"])

        # Wait until we have u_ini and y_ini arrays of length T_INI, and we have an appropriate speed
        if (states["linear_vel_x"] < .3 or
                len(self.initial_inputs[0]) != self.config.T_INI or len(self.initial_outputs[0]) != self.config.T_INI):
            self.last_acceleration = self.config.MAX_ACCEL if states["linear_vel_x"] < .3 else .0
            return 0.0, self.last_acceleration, None, None, None, None, None, None

        # Check for the correct waypoint initialization
        if waypoints is not None:
            if waypoints.shape[1] < 3 or len(waypoints.shape) != 2:
                raise ValueError("Waypoints needs to be a (Nxm), m >= 3, numpy array!")
            self.waypoints = waypoints
        else:
            if self.waypoints is None:
                raise ValueError(
                    "Please set waypoints to track during planner instantiation or when calling plan()"
                )

        # Initialize the vehicle state
        vehicle_state = State(
            x=states["pose_x"],
            y=states["pose_y"],
            delta=states["delta"],
            v=states["linear_vel_x"],
            yaw=states["pose_theta"],
            yawrate=states["ang_vel_z"],
            beta=states["beta"],
        )

        # Calculate the next reference trajectory for the next T steps: [x, y, v, yaw]
        self.ref_path = self.calc_ref_trajectory_kinematic(
            vehicle_state, self.waypoints
        )

        # Create state vector based on current vehicle state: x-position, y-position, velocity, heading
        x0 = [vehicle_state.x, vehicle_state.y, vehicle_state.v, vehicle_state.yaw]

        # Path prediction with u from the last iteration
        path_predict = self.predict_motion_kinematic(x0, self.mpc_acceleration, self.mpc_steering_angle, self.ref_path)

        # Run MPC
        self.mpc_acceleration, self.mpc_steering_angle, self.mpc_x, self.mpc_y, mpc_yaw, mpv_vel = self.mpc_prob_solve_kinematic(
            self.ref_path, x0, self.initial_inputs, self.initial_outputs
        )

        acceleration = self.mpc_acceleration[0]
        self.last_acceleration = acceleration

        # self.mpc_steering_angle[0] and vehicle_state.delta describe the current steering angle ([rad]).
        # As control input we need steering velocity ([rad]/[s]).
        # steering_vel == steering velocity to get from vehicle_state.delta to self.mpc_steering_angle[0] in one ts.
        steering_vel = (self.mpc_steering_angle[0] - vehicle_state.delta) / self.config.DTK

        return (steering_vel,
                acceleration,
                self.ref_path[0],  # Reference Trajectory for next T steps: x
                self.ref_path[1],  # Reference Trajectory for next T steps: y
                self.ref_path[2],  # Reference Trajectory for next T steps: v
                self.ref_path[3],  # Reference Trajectory for next T steps: yaw
                path_predict[0],  # Predicted path x
                path_predict[1]  # Predicted path y
                )

    def calc_ref_trajectory_kinematic(self, state: State, ref_traj: list[np.ndarray]) -> np.ndarray:
        """
        Calculates the reference trajectory for a kinematic model using the provided state 
        and reference course parameters. The function computes the nearest setpoint on
        the reference trajectory and creates a path of pre-defined length based on the
        current state, velocity, and reference trajectory properties.
    
        Args:
            state: Current state of the vehicle, including position, velocity, and yaw.
                The state object should have attributes x, y, v (velocity), and yaw 
                (current orientation in radians).
            ref_traj: List of numpy arrays defining the reference trajectory:
                - ref_traj[0]: Array of x-coordinates denoting the reference course
                - ref_traj[1]: Array of y-coordinates denoting the reference course
                - ref_traj[2]: Array of yaw angles corresponding to the reference course points
                            Must be wrapped to the range [-π, π]
                - ref_traj[3]: Array of speed profile values for each coordinate
    
        Returns:
            np.ndarray: Reference trajectory array, organized into rows representing 
            state parameters (x, y, speed, yaw) and columns representing the trajectory
            points over a sequence of prediction steps defined by `self.config.TK`
            (time steps).
        """

        cx = ref_traj[0]  # Trajectory x-Position
        cy = ref_traj[1]  # Trajectory y-Position 
        cyaw = ref_traj[2]  # Trajectory Heading angle
        sp = ref_traj[3]  # Trajectory Velocity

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
        ref_traj[3, :] = cyaw[ind_list]

        return ref_traj

    """
        MPC solver
    """

    def mpc_prob_init_kinematic(self):
        """
        Initializes and formulates the Model Predictive Control (MPC) optimization problem for a kinematic vehicle model
        using a Data-Enabled Predictive Control (DeePC) framework. The method normalizes states, samples trajectory data,
        constructs prediction matrices, and sets up the objective function and constraints of the optimal control problem.

        This method encompasses the following essential steps:
        1. Normalizes initial positions and yaw angles for consistency.
        2. Samples input and output trajectory data using specified sampling strategies.
        3. Divides trajectory matrices into past and future components.
        4. Generates prediction matrices such as System Predictor Coefficients (SPCs).
        5. Initializes variables for states, control inputs, and slack terms.
        6. Constructs an objective function integrating penalties for deviation, regularization, and constraints.
        7. Encodes problem constraints such as input/state limits and steering speed constraints.
        8. Sets up the complete optimization problem in CVXPY format.

        Attributes:
            data.input_matrix (np.ndarray): Input trajectory matrix of the dataset.
            data.output_matrix (np.ndarray): Output trajectory matrix of the dataset.
            number_of_trajectories (int): Number of trajectories selected for the optimization.
            input_matrix_past (np.ndarray): Past component of the input matrix.
            input_matrix_future (np.ndarray): Future component of the input matrix.
            output_matrix_past (np.ndarray): Past component of the output matrix.
            output_matrix_future (np.ndarray): Future component of the output matrix.
            SPC_predictor (np.ndarray): Predictor matrix for system predictions.
            xk (cvxpy.Variable): State vector variable for the system.
            uk (cvxpy.Variable): Control input vector variable for the system.
            g (cvxpy.Variable): DeePC optimization vector (regularization variable).
            sigma_y (cvxpy.Variable): Slack variable for output matrix deviations.
            sigma_u (cvxpy.Variable): Slack variable for input matrix deviations.
            contextual_input_matrix_past (cvxpy.Parameter): Contextual matrix for past inputs.
            contextual_input_matrix_future (cvxpy.Parameter): Contextual matrix for future inputs.
            contextual_output_matrix_past (cvxpy.Parameter): Contextual matrix for past outputs.
            contextual_output_matrix_future (cvxpy.Parameter): Contextual matrix for future outputs.
            initial_inputs_k (cvxpy.Parameter): Initial input parameters for the optimization problem.
            initial_outputs_k (cvxpy.Parameter): Initial output parameters for the optimization problem.
            x0k (cvxpy.Parameter): Initial state parameter for the optimization problem.
            ref_traj_k (cvxpy.Parameter): Reference trajectory parameter for the system.
            MPC_prob (cvxpy.Problem): Optimization problem object for the MPC framework.
        """

        # DeePC Normalize initial positions to always be [0, 0]
        self.data.output_matrix = normalize_positions(self.data.output_matrix)
        # DeePC Normalize initial yaw to always be 0
        self.data.output_matrix = normalize_heading_angle(self.data.output_matrix)

        # Sample trajectories based on the configured strategy
        if self.config.SAMPLING == "leverage":
            self.data.input_matrix, self.data.output_matrix = deterministic_leverage_score_sampling(
                deepcopy(self.data.input_matrix), deepcopy(self.data.output_matrix), self.config.NUM_TRAJ)
        elif self.config.SAMPLING == "random":
            self.input_matrix, self.output_matrix = random_sampling(self.data.input_matrix, self.data.output_matrix,
                                                                    self.config.NUM_TRAJ)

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

        self.sigma_y = cvxpy.Variable((self.config.NXK, self.config.T_INI))  # DeePC slack variable
        self.sigma_u = cvxpy.Variable((self.config.NU, self.config.T_INI))  # DeePC slack variable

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
        objective += lambda_g * cvxpy.quad_form(self.g,
                                                np.diag(np.ones(self.number_of_trajectories))) * self.config.NUM_TRAJ

        # Objective 5: Penalize slack
        objective += lambda_sigma_y * cvxpy.quad_form(cvxpy.vec(self.sigma_y),
                                                      np.diag(np.ones(self.config.NXK * self.config.T_INI)))
        objective += lambda_sigma_u * cvxpy.quad_form(cvxpy.vec(self.sigma_u),
                                                      np.diag(np.ones(self.config.NU * self.config.T_INI)))

        # Constraint 1: DeePC trajectory matrices
        constraints += [
            self.contextual_input_matrix_past @ self.g == cvxpy.vec(self.initial_inputs_k) + cvxpy.vec(self.sigma_u),
            self.contextual_output_matrix_past @ self.g == cvxpy.vec(self.initial_outputs_k) + cvxpy.vec(self.sigma_y),
            self.contextual_input_matrix_future @ self.g == cvxpy.vec(self.uk),
            self.contextual_output_matrix_future @ self.g == cvxpy.vec(self.xk[:, 1:])
        ]

        # Constraint 2: Steering speed limit
        constraints += [
            cvxpy.abs(cvxpy.diff(self.uk[1, :]))
            <= self.config.MAX_DSTEER * self.config.DTK
        ]

        # Constraint 3: State and control input bounds
        constraints += [self.xk[:, 0] == self.x0k]  # initial condition
        constraints += [self.xk[2, :] <= self.config.MAX_SPEED]
        constraints += [self.xk[2, :] >= self.config.MIN_SPEED]
        constraints += [cvxpy.abs(self.uk[0, :]) <= self.config.MAX_ACCEL]
        constraints += [cvxpy.abs(self.uk[1, :]) <= self.config.MAX_STEER]

        # Constraint 4: Slack variable
        # constraints += [cvxpy.vec(self.sigma_y) >= 0]

        # Create the optimization problem in CVXPY and setup the woR_Kspace
        self.MPC_prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)

    def mpc_prob_solve_kinematic(self, ref_traj, x0, initial_inputs, initial_outputs):
        """
        Solves a kinematic model predictive control (MPC) problem using optimization techniques. The function
        normalizes the input trajectory, applies contextual sampling if specified, and utilizes a solver such
        as OSQP or GUROBI to find an optimal solution for vehicle control inputs and trajectory predictions.

        This method ensures consistency with historical trajectory data and adapts predictions by considering
        selected reference trajectories and past inputs if contextual sampling is enabled. Post-optimization,
        results like predicted trajectory, control commands, and resolved output matrices are provided for
        further visualization and use.

        Args:
            ref_traj: Reference trajectory to be tracked by the vehicle.
            x0: Current state of the vehicle used for trajectory normalization.
            initial_inputs: Initial control inputs for the MPC problem (e.g., acceleration, steering commands).
            initial_outputs: Initial output states used as reference for denormalized trajectory calculations.

        Returns:
            Tuple containing:
            - oa: Optimized acceleration commands.
            - odelta: Optimized steering commands.
            - ox: X-coordinates of the resultant trajectory.
            - oy: Y-coordinates of the resultant trajectory.
            - oyaw: Yaw/heading angles of the resultant trajectory.
            - ov: Velocities corresponding to the resultant trajectory.
        """

        x0_normalized = [np.float32(0.0), np.float32(0.0), x0[2], np.float32(0.0)]

        self.x0k.value = x0_normalized

        initial_inputs = np.array(initial_inputs)
        initial_outputs_normalized = normalize_trajectory(initial_outputs, x0)

        # normalize trajectory
        ref_traj_normalized = normalize_trajectory(ref_traj, x0)
        self.ref_traj_k.value = ref_traj_normalized

        self.initial_inputs_k.value = np.array(initial_inputs)
        self.initial_outputs_k.value = initial_outputs_normalized

        # Apply contextual sampling or use initially sampled trajectories
        if self.config.SAMPLING == "contextual":
            distances = dp.compute_state_space_distance(np.concatenate((np.matrix.flatten(initial_inputs,
                                                                                          order='F'),
                                                                        np.matrix.flatten(initial_outputs_normalized,
                                                                                          order='F'))),
                                                        np.vstack((self.input_matrix_past, self.output_matrix_past)))

            # select the trajectories most "similar" to the test trajectory
            selected_indices = np.argsort(distances)[:self.config.NUM_TRAJ]  # Indices of the N closest trajectories
            selected_indices = np.sort(selected_indices)

            self.contextual_input_matrix_past.value = deepcopy(self.input_matrix_past[:, selected_indices])
            self.contextual_input_matrix_future.value = deepcopy(self.input_matrix_future[:, selected_indices])
            self.contextual_output_matrix_past.value = deepcopy(self.output_matrix_past[:, selected_indices])
            self.contextual_output_matrix_future.value = deepcopy(self.output_matrix_future[:, selected_indices])
        else:
            self.contextual_input_matrix_past.value = deepcopy(self.input_matrix_past)
            self.contextual_input_matrix_future.value = deepcopy(self.input_matrix_future)
            self.contextual_output_matrix_past.value = deepcopy(self.output_matrix_past)
            self.contextual_output_matrix_future.value = deepcopy(self.output_matrix_future)

        # Solve the optimization problem in CVXPY
        # Solver selections: cvxpy.OSQP; cvxpy.GUROBI
        self.MPC_prob.solve(solver=cvxpy.OSQP, verbose=self.config.VERBOSE, warm_start=True)

        if (
                self.MPC_prob.status == cvxpy.OPTIMAL
                or self.MPC_prob.status == cvxpy.OPTIMAL_INACCURATE
        ):
            # Get vehicle states
            ox_normalized = get_nparray_from_matrix(self.xk.value[0, :])
            oy_normalized = get_nparray_from_matrix(self.xk.value[1, :])
            ov_normalized = get_nparray_from_matrix(self.xk.value[2, :])
            oyaw_normalized = get_nparray_from_matrix(self.xk.value[3, :])

            [ox, oy, ov, oyaw] = denormalize_trajectory(
                [ox_normalized, oy_normalized, ov_normalized, oyaw_normalized], x0)

            # Get control inputs
            oa = get_nparray_from_matrix(self.uk.value[0, :])
            odelta = get_nparray_from_matrix(self.uk.value[1, :])

            # Prepare plotting/drawing
            og = get_nparray_from_matrix(self.g.value)
            ooutput_matrix_past = get_nparray_from_matrix(self.contextual_output_matrix_past.value)
            ooutput_matrix_past = ooutput_matrix_past.reshape(self.config.T_INI * self.config.NXK, self.config.NUM_TRAJ)
            ooutput_matrix_future = get_nparray_from_matrix(self.contextual_output_matrix_future.value)
            ooutput_matrix_future = ooutput_matrix_future.reshape(self.config.TK * self.config.NXK,
                                                                  self.config.NUM_TRAJ)
            ooutput_matrix = np.concatenate((ooutput_matrix_past, ooutput_matrix_future), axis=0)
            predicted_outputs = np.concatenate((ox_normalized, oy_normalized, ov_normalized, oyaw_normalized))
            predicted_outputs = predicted_outputs.reshape(self.config.TK + 1, 4, order='F')

            self.initial_outputs_plot = initial_outputs_normalized
            self.reference_trajectory_plot = ref_traj_normalized
            self.predicted_outputs_plot = predicted_outputs
            self.g_plot = og
            self.output_matrix_plot = ooutput_matrix

            if self.config.DEBUG:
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

    """
        PLOTTING
    """

    def plot_plan(self, initial_outputs=None, reference_outputs=None, predicted_outputs=None, g=None,
                  output_matrix=None):
        """
        Generates a 2D trajectory plot with annotated details such as the initial outputs,
        reference outputs, predicted outputs, and training trajectories. The function can
        work with default data stored in instance variables or utilize the provided input
        arguments. It provides a customizable visualization environment with efficient batch
        rendering of data and optional arrow annotations for angles.

        Args:
            initial_outputs: Array-like object for initial outputs, where the first,
                second, and fourth rows correspond to x-coordinates, y-coordinates, and angles
                respectively. Defaults to instance-stored initial output data if not provided.
            reference_outputs: Array-like object for reference trajectory outputs, where
                indices correspond to x-coordinates, y-coordinates, and angles. Defaults to
                instance-stored reference trajectory data if not provided.
            predicted_outputs: Optional 2D array of predicted outputs including x-coordinates,
                y-coordinates, and angles. Defaults to instance-stored predicted output data
                if not supplied.
            g: 1D array representing weights or importance factors for training trajectories.
                Must be normalized to determine the relevant trajectories for planar plotting.
                Defaults to instance-stored weight data if none is provided.
            output_matrix: Matrix-like object where each column contains x and y coordinates
                for training trajectory segments. Defaults to instance-stored data if not provided.

        Returns:
            tuple: A tuple (fig, ax) of the created Matplotlib figure and axes, where
                the figure contains the generated plot and the axes provides access
                to the plot's elements for customization or further use.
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
        ax.plot(initial_outputs[0, :], -initial_outputs[1, :], label="Initial Outputs", color="tab:green",
                linewidth=1.5)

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
        Renders the plan inside a Pygame window. This function visualizes various trajectories
        and outputs on the Pygame screen, including initial outputs, reference trajectory,
        predicted trajectory, and training trajectories, along with corresponding headings.

        It utilizes Pygame to render appropriate visual elements and handles scaling of
        coordinates for rendering on the screen. The function includes internal helper
        methods for coordinate transformation and drawing arrows for visualizing headings.

        Args:
            screen: A Pygame surface object onto which the visualization is drawn.
            initial_outputs: A numpy array containing the initial trajectory points and orientation.
            reference_outputs: A numpy array representing the reference trajectory points and orientation.
            predicted_outputs: A numpy array holding values of the predicted trajectory points and orientation.
            g: A numpy array used for transparency scaling visualization.
            output_matrix: A numpy array with the trajectory points of training samples.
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
            return int(x * SCALE_FACTOR + self.config.PLOT_WINDOW_SIZE[0] // 2), int(
                self.config.PLOT_WINDOW_SIZE[1] // 2 - y * SCALE_FACTOR)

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
        if self.mpc_x is not None and self.mpc_y is not None:
            e.render_lines(np.array([self.mpc_x, self.mpc_y]).T, color=(0, 0, 128), size=2)

    """
        Still needed?
    """

    def predict_motion_kinematic(self, x0: list, u_acceleration: list, u_steering: list,
                                 ref_path: np.ndarray) -> np.ndarray:
        """
        Predict the future motion of a vehicle given the initial state and control inputs.

        Args:
            x0: Initial state vector [x_pos, y_pos, velocity, yaw].
            u_acceleration: List of acceleration control inputs over time horizon.
            u_steering: List of steering angle control inputs over time horizon.
            ref_path: Reference trajectory states (Nx4) [x, y, velocity, yaw].

        Returns:
            numpy.ndarray: Predicted state trajectory over specified time horizon.
        """
        # Create initial state trajectory array, zeroed
        path_predict = ref_path * 0.0

        # Copy initial state x0 to first timestep
        path_predict[:, 0] = x0

        # Initialize state object with x0 values
        state = State(x=x0[0], y=x0[1], v=x0[2], yaw=x0[3])

        # Predict future states using control inputs ai, di
        for ai, di, i in zip(u_acceleration, u_steering, range(1, ref_path.shape[1] + 1)):
            state = self.update_state_kinematic(state, ai, di)

            path_predict[0, i] = state.x  # x position
            path_predict[1, i] = state.y  # y position
            path_predict[2, i] = state.v  # velocity
            path_predict[3, i] = state.yaw  # yaw angle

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
