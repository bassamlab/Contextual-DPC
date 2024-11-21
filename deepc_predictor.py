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
from f1tenth_planning.utils.utils import nearest_point
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix, diags
from collections import deque

@dataclass
class deepc_config:
    NXK: int = 4  # length of kinematic state vector: z = [x, y, v, yaw]
    NU: int = 2  # length of input vector: u = = [steering speed, acceleration]
    TK: int = 5  # finite time horizon length kinematic
    Tini: int = 5 # number of past inputs and outputs used for implicit state estimation
    NUM_TRAJ = 200 # number of trajectories to sample from the data matrix
    Rk: list = field(
        default_factory=lambda: np.diag([0.1, 20.0])
    )  # input cost matrix, penalty for inputs - [accel, steering_speed]
    Rdk: list = field(
        default_factory=lambda: np.diag([0.1, 10.0])
    )  # input difference cost matrix, penalty for change of inputs - [accel, steering_speed]
    Qk: list = field(
        default_factory=lambda: np.diag([10, 10, 3.5, 0.1])
    )  # state error cost matrix, for the the next (T) prediction time steps [x, y, v, yaw]
    Qfk: list = field(
        default_factory=lambda: np.diag([5, 5, 3.5, 0.1])
    )  # final state error matrix, penalty  for the final state constraints: [x, y, v, yaw]
    LAMBDA_g: float = 50 # Weight for regularization of g
    LAMBDA_sigma: float = 100000 # Weight for slack variable sigma
    N_IND_SEARCH: int = 20  # Search index number
    DTK: float = 0.1  # time step [s] kinematic
    dlk: float = 0.03  # dist step [m] kinematic
    #dlk: float = 0.1
    LENGTH: float = 0.58  # Length of the vehicle [m]
    WIDTH: float = 0.31  # Width of the vehicle [m]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # maximum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MAX_DSTEER: float = np.deg2rad(180.0)  # maximum steering speed [rad/s]
    MAX_SPEED: float = 6.0  # maximum speed [m/s]
    MIN_SPEED: float = 0.0  # minimum backward speed [m/s]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    FILEPATH = "data/inputs_outputs33.csv"
    DEBUG = False


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    delta: float = 0.0
    v: float = 0.0
    yaw: float = 0.0
    yawrate: float = 0.0
    beta: float = 0.0


class DeePCPredictor:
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
        config=deepc_config(),
        debug=False,
    ):
        self.data = data
        self.config = config
        self.initial_inputs = [deque(maxlen=self.config.Tini), deque(maxlen=self.config.Tini)]
        self.initial_outputs = [deque(maxlen=self.config.Tini), deque(maxlen=self.config.Tini), deque(maxlen=self.config.Tini), deque(maxlen=self.config.Tini)]
        self.last_accl = 0.0
        self.odelta_v = None
        self.oa = None
        self.odelta = None
        self.ref_path = None
        self.ox = None
        self.oy = None
        self.init_flag = 0
        self.debug = debug
        #self.mpc_prob_init_kinematic()

        self.drawn_waypoints = []

        if self.config.DEBUG:
            self.fig, self.ax = plt.subplots()

    def predict_outputs(self, initial_inputs, initial_outputs, future_inputs):
        # Preprocess initial outputs
        initial_inputs = initial_inputs.reshape(self.config.NU, self.config.Tini, order='F')
        initial_outputs = initial_outputs.reshape(self.config.NXK, self.config.Tini, order='F')

        x0 = initial_outputs[:,-1]

        normalized_outputs = self.normalize_trajectory(initial_outputs, x0)

        # Define CVXPY Variables
        outputs = cvxpy.Variable((self.config.NXK, self.config.TK))
        g = cvxpy.Variable(self.data.input_matrix.shape[1])

        # Objective function (example: sum of squares of `g`)
        objective = cvxpy.quad_form(g, np.diag(np.ones(g.shape[0])))
        #objective = cvxpy.norm1(g)

        # Constraints based on DeePC's input/output matrices
        print(cvxpy.vec(initial_inputs).value)
        print(cvxpy.vec(normalized_outputs).value)
        print(cvxpy.vec(future_inputs).value)
        constraints = [
            self.data.input_matrix[:self.config.Tini * self.config.NU, :] @ g == cvxpy.vec(initial_inputs),
            self.data.output_matrix[:self.config.Tini * self.config.NXK, :] @ g == cvxpy.vec(normalized_outputs),
            self.data.input_matrix[self.config.Tini * self.config.NU:] @ g == cvxpy.vec(future_inputs),
            self.data.output_matrix[self.config.Tini * self.config.NXK:] @ g == cvxpy.vec(outputs)
        ]

        # Solve the optimization problem
        self.prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.prob.solve(solver=cvxpy.OSQP, verbose=True, warm_start=True)

        if (
                self.prob.status == cvxpy.OPTIMAL
                or self.prob.status == cvxpy.OPTIMAL_INACCURATE
        ):
            # Postprocess outputs
            ox_normalized = self.get_nparray_from_matrix(outputs.value[0, :])
            oy_normalized = self.get_nparray_from_matrix(outputs.value[1, :])
            ov_normalized = self.get_nparray_from_matrix(outputs.value[2, :])
            oyaw_normalized = self.get_nparray_from_matrix(outputs.value[3, :])

            predicted_outputs = self.denormalize_trajectory([ox_normalized, oy_normalized, ov_normalized, oyaw_normalized],
                                                         x0)

        else:
            print("Error: Cannot solve optimization problem...")
            predicted_outputs = None
        return predicted_outputs, g.value

    def get_nparray_from_matrix(self, x):
        return np.array(x).flatten()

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
        for new_angle in angles:
            if new_angle > np.pi:
                new_angle = (-2*np.pi) + new_angle
            elif new_angle < -np.pi:
                new_angle = 2*np.pi + new_angle
            else:
                new_angle = new_angle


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

    def read_data(self, filename):

        # Initialize variables to store parameter value and data matrix
        sample_time = None
        data_matrix = []

        # Open the CSV file
        with open(filename, 'r') as csvfile:
            csvreader = csv.reader(csvfile, delimiter=' ')
            
            # Read the first row to get the parameter value
            #sample_time = next(csvreader)[0]
            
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
        input_matrix = data_matrix[:,:number_of_inputs]
        output_matrix = data_matrix[:,number_of_inputs:]

        subtrajectory_length = estimation_horizon + prediction_horizon

        input_hankel_matrix = self.make_hankel_matrix(input_matrix, subtrajectory_length)
        output_hankel_matrix = self.make_hankel_matrix(output_matrix, subtrajectory_length)

        return input_hankel_matrix, output_hankel_matrix

    def make_hankel_matrix(self, trajectory, subtrajectory_length):
        # Define parameters
        trajectory_length = trajectory.shape[0]  # Length of long trajectory
        number_of_values_per_timestep = trajectory.shape[1] # number of values per timestep, e.g. number of inputs and outputs
        number_of_subtrajectories = trajectory_length - subtrajectory_length + 1

        # Create an empty matrix to hold subtrajectories
        hankel_matrix = np.zeros((subtrajectory_length*number_of_values_per_timestep, number_of_subtrajectories))

        for i in range(number_of_subtrajectories):
            hankel_matrix[:, i] = trajectory[i:i+subtrajectory_length, :].flatten('C')

        return hankel_matrix

    def normalize_positions(self, output_matrix):
        number_of_trajectories = output_matrix.shape[1]

        for i in range(number_of_trajectories):
            trajectory = output_matrix[:,i]
            #print("before")
            #print(trajectory)
            reference_x_position = copy.copy(trajectory[16])
            reference_y_position = copy.copy(trajectory[17])

            for j in range(int(len(trajectory)/4)):
                trajectory[j*4] = trajectory[j*4] - reference_x_position
                trajectory[j*4+1] = trajectory[j*4+1] - reference_y_position
            #print("after")
            #print(trajectory)
        
        return output_matrix


    def normalize_heading_angle(self, output_matrix):
        number_of_trajectories = output_matrix.shape[1]
        #fig, ax = plt.subplots()

        for i in range(number_of_trajectories):
            trajectory = output_matrix[:,i]
            #print("before")
            #print(output_matrix[:,i])
            #ax.plot(trajectory[0::4], trajectory[1::4],label="before")
            #plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
            #print("before")
            #print(trajectory)
            #reference_heading_angle = copy.copy(trajectory[19])
            reference_heading_angle = copy.copy(trajectory[19])
            reference_x_position = copy.copy(trajectory[16])
            reference_y_position = copy.copy(trajectory[17])

            for j in range(int(len(trajectory)/4)):
                x_position = copy.copy(trajectory[j*4])
                y_position = copy.copy(trajectory[j*4+1])
                # rotate around origin by heading angle
                trajectory[j*4] = (x_position-reference_x_position)*np.cos(-reference_heading_angle) - (y_position-reference_y_position)*np.sin(-reference_heading_angle) + reference_x_position
                trajectory[j*4+1] = (y_position-reference_y_position)*np.cos(-reference_heading_angle) + (x_position-reference_x_position)*np.sin(-reference_heading_angle) + reference_y_position
                # normalize heading angle
                new_heading = (trajectory[j*4+3]-reference_heading_angle)
                if new_heading > np.pi:
                    trajectory[j*4+3] = -2*np.pi + new_heading
                    #trajectory[j*4+3] = -(new_heading%np.pi)
                elif new_heading < -np.pi:
                    trajectory[j*4+3] = 2*np.pi + new_heading
                else:
                    trajectory[j*4+3] = new_heading
            #print("after")
            #print(output_matrix[:,i])
            #ax.plot(trajectory[0::4], trajectory[1::4], label="after")
            #plt.arrow(trajectory[16], trajectory[17], np.cos(trajectory[19])/10, np.sin(trajectory[19])/10)
            #print("after")
            #print(trajectory)
            #plt.legend(loc="upper left")
            #plt.show(block=False)
            #plt.pause(0.2)

            #plt.cla()
        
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
        leverage_scores = np.sum(Vt**2, axis=0)  # Sum of squared rows of Vt for leverage scores

        # Step 2: Normalize leverage scores to form a probability distribution
        probabilities = leverage_scores / np.sum(leverage_scores)

        # Step 3: Sample indices based on leverage scores
        selected_indices = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False, p=probabilities)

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

        # Compute leverage scores using SVD on the output matrix
        U, s, Vt = np.linalg.svd(output_matrix, full_matrices=False)
        leverage_scores = np.sum(Vt**2, axis=0)

        # Select the indices of the top columns by leverage score
        selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]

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
