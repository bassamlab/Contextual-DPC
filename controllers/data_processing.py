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
from typing import Optional, Tuple
from numpy.typing import NDArray
import csv
import matplotlib.pyplot as plt
import cvxpy
import numpy as np
import copy
from utils.utils import nearest_point
from scipy.linalg import block_diag
from scipy.sparse import block_diag, csc_matrix, diags
from collections import deque
from dtaidistance import dtw

    
def read_data(filename):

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

def make_input_output_matrices(data_matrix, estimation_horizon, prediction_horizon):
    # parameters
    number_of_inputs = 2
    number_of_outputs = 5

    # split data into inputs and outputs
    input_matrix = data_matrix[:,:number_of_inputs]
    output_matrix = data_matrix[:,number_of_inputs:]

    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(input_matrix, subtrajectory_length)
    output_hankel_matrix = make_hankel_matrix(output_matrix, subtrajectory_length)

    return input_hankel_matrix, output_hankel_matrix

def make_hankel_matrix(trajectory, subtrajectory_length):
    # Define parameters
    trajectory_length = trajectory.shape[0]  # Length of long trajectory
    number_of_values_per_timestep = trajectory.shape[1] # number of values per timestep, e.g. number of inputs and outputs
    number_of_subtrajectories = trajectory_length - subtrajectory_length + 1

    # Create an empty matrix to hold subtrajectories
    hankel_matrix = np.zeros((subtrajectory_length*number_of_values_per_timestep, number_of_subtrajectories))

    for i in range(number_of_subtrajectories):
        hankel_matrix[:, i] = trajectory[i:i+subtrajectory_length, :].flatten('C')

    return hankel_matrix

def normalize_positions(output_matrix):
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


def normalize_heading_angle(output_matrix):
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

def compute_state_space_distance(
    trajectory: np.ndarray,
    trajectory_matrix: np.ndarray,
) -> np.ndarray:
    """
    Calculates the normalized Euclidean distance between a current trajectory
    (initial inputs + initial outputs) and a matrix of training trajectories.

    Args:
        initial_inputs (np.ndarray): The initial input trajectory of shape (T * m,).
        initial_outputs (np.ndarray): The initial output trajectory of shape (T * p,).
        input_matrix_past (np.ndarray): The past input trajectories of shape (T * m, N),
                                        where N is the number of past trajectories.
        output_matrix_past (np.ndarray): The past output trajectories of shape (T * p, N).

    Returns:
        np.ndarray: The normalized Euclidean distances to each past trajectory (shape (N,)).
    """

    # Ensure shape consistency
    if trajectory.ndim != 1:
        raise ValueError("Trajectory be 1D arrays.")
    if trajectory_matrix.ndim != 2:
        raise ValueError("Trajectory matrix must be 2D array.")
    if trajectory.shape[0] != trajectory_matrix.shape[0]:
        raise ValueError("Trajectory must match the first dimension of the trajectory matrix.")


    #print(future_outputs)

    # Compute standard deviation across all past trajectories for normalization
    std_dev = np.std(trajectory_matrix, axis=1, ddof=1)
    std_dev[std_dev == 0] = 1  # Prevent division by zero

    # Compute the normalized Euclidean distance
    #distances = np.sqrt(
    #    np.sum(
    #        ((input_matrix_past - initial_inputs[:, np.newaxis]) / std_dev_inputs_past[:, np.newaxis]) ** 2,
    #        axis=0)
    #)
    distances = np.sqrt(
        np.sum(
            ((trajectory_matrix - trajectory[:, np.newaxis]) / std_dev[:, np.newaxis]) ** 2,
        axis=0)
    )
    #distances += np.sqrt(
    #    np.sum(
    #        ((output_matrix_future - future_outputs[:, np.newaxis]) / std_dev_outputs_future[:, np.newaxis]) ** 2,
    #        axis=0)
    #)


    return distances

def calculate_velocity_distance(
    current_trajectory: np.ndarray,
    training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates the average state-space distance between a current trajectory
    and a matrix of training trajectories stored as columns.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T * d,).
        training_data_matrix (np.ndarray): The training data matrix of shape (T * d, N),
                                           where N is the number of training trajectories.

    Returns:
        float: The average state-space distance.
    """
    # Ensure type safety for input arrays
    if current_trajectory.ndim != 1:
        raise ValueError("Current trajectory must be a 1D array of shape (T * d,).")
    if training_data_matrix.ndim != 2:
        raise ValueError("Training data matrix must be a 2D array of shape (T * d, N).")
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError("Trajectory length (T * d) must match the first dimension of training data matrix.")

    # Compute the Euclidean distance between the current trajectory and each training trajectory
    distances = np.linalg.norm(training_data_matrix[2::5,:] - current_trajectory[2::5, np.newaxis], axis=0)

    # Return the average distance across all training trajectories
    return distances

def calculate_distance_percentiles(
    current_trajectory: np.ndarray,
    training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates the average state-space distance between a current trajectory
    and a matrix of training trajectories stored as columns.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T * d,).
        training_data_matrix (np.ndarray): The training data matrix of shape (T * d, N),
                                           where N is the number of training trajectories.

    Returns:
        float: The average state-space distance.
    """
    # Ensure type safety for input arrays
    if current_trajectory.ndim != 1:
        raise ValueError("Current trajectory must be a 1D array of shape (T * d,).")
    if training_data_matrix.ndim != 2:
        raise ValueError("Training data matrix must be a 2D array of shape (T * d, N).")
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError("Trajectory length (T * d) must match the first dimension of training data matrix.")

    # Compute the Euclidean distance between the current trajectory and each training trajectory
    distances = np.linalg.norm(training_data_matrix - current_trajectory[:, np.newaxis], axis=0)

    # Return the average distance across all training trajectories
    return float(np.percentile(distances,25)), float(np.percentile(distances,50)), float(np.percentile(distances,75))

def calculate_dtw_distance(
    current_trajectory: np.ndarray,
    training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates DTW-based distances between a current trajectory and training trajectories.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T * d,).
        training_data_matrix (np.ndarray): The training data matrix of shape (T * d, N).

    Returns:
        float: Average DTW distance, variance, and standard deviation.
    """
    distances = []
    for i in range(training_data_matrix.shape[1]):
        training_trajectory = training_data_matrix[:, i].reshape(-1, 1)
        distance = dtw.distance(current_trajectory.reshape(-1, 1), training_trajectory)
        distances.append(distance)

    distances = np.array(distances)
    return float(np.mean(distances)), float(np.var(distances)), float(np.std(distances))

def compute_curvature(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Computes the curvature at each point in a 2D trajectory.

    Args:
        x (np.ndarray): x-coordinates of the trajectory.
        y (np.ndarray): y-coordinates of the trajectory.

    Returns:
        np.ndarray: Curvature values at each point in the trajectory.
    """
    # Compute first derivatives
    dx = np.gradient(x)
    dy = np.gradient(y)

    # Compute second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # Compute curvature
    curvature = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2)**(3/2)

    # Handle division by zero for straight lines
    curvature[np.isnan(curvature)] = 0

    return curvature

def compute_curvature_distance(current_trajectory: np.ndarray,
    training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Computes the curvature distance between a trajectory and a set of training trajectories.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T, 2), where T is the number of time steps.
        training_data_matrix (np.ndarray): Training trajectories of shape (N, T, 2),
                                           where N is the number of trajectories.

    Returns:
        np.ndarray, variance, and standard deviation of the curvature distances.
    """
    # Compute curvature for the current trajectory
    T = int(copy.deepcopy(current_trajectory).shape[0]/4)
    current_trajectory = current_trajectory.reshape(T, 4)
    x, y = current_trajectory[:, 0], current_trajectory[:, 1]
    test_curvature = compute_curvature(x, y)

    # Compute curvatures for all training trajectories
    distances = []
    # Iterate over each column in the training data matrix
    distances = []
    for i in range(training_data_matrix.shape[1]):
        # Extract the training trajectory and reshape to (T, 4)
        training_trajectory = training_data_matrix[:, i].reshape(T, 4)
        x_train, y_train = training_trajectory[:, 0], training_trajectory[:, 1]

        # Compute curvature for the training trajectory
        training_curvature = compute_curvature(x_train, y_train)

        # Compute Euclidean distance between curvature sequences
        min_length = min(len(test_curvature), len(training_curvature))
        distance = np.linalg.norm(test_curvature[:min_length] - training_curvature[:min_length])
        distances.append(distance)

    # Convert to numpy array for statistical operations
    distances = np.array(distances)

    # Return mean, variance, and standard deviation
    return distances

def contextual_sampling(output_matrix, output_trajectory, num_samples, debug=False):
    """
    Perform contextual sampling to select a subset of columns from output_matrix and output_trajectory.
    Select the subset of columns, such that they are closest to the current output trajectory in terms
    of the Euclidean distance.

    Args:
        output_matrix (ndarray): 2D array of shape (D, N), where each column is a flattened trajectory.
        output_trajectory (ndarray): 1D array of shape (D,), the current trajectory to compare against.
        num_samples (int): Number of columns to sample.

    Returns:
        sampled_output_matrix (ndarray): 2D array of shape (D, num_samples) with the closest trajectories.
    """
    # Compute Euclidean distances from the current trajectory to all columns
    diffs = output_matrix - output_trajectory[:, np.newaxis]  # shape (D, N)
    dists = np.linalg.norm(diffs, axis=0)  # shape (N,)

    # Get indices of the closest trajectories
    closest_indices = np.argsort(dists)[:num_samples]

    if debug:
        plot_contextual_sampling(output_matrix, output_trajectory, output_matrix[:,closest_indices], 5)

    # Return the sampled columns
    return closest_indices

def leverage_score_sampling(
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
    leverage_scores = np.sum(Vt**2, axis=0)

    # Select the indices of the top columns by leverage score
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]

    # Select the columns for both input_matrix and output_matrix
    reduced_input_matrix = input_matrix[:, selected_indices]
    reduced_output_matrix = output_matrix[:, selected_indices]

    return reduced_input_matrix, reduced_output_matrix


def random_sampling(
        input_matrix: NDArray[np.float64],
        output_matrix: NDArray[np.float64],
        num_columns_to_sample: int,
        seed: Optional[int] = None
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Perform random sampling to select a subset of columns from input_matrix and output_matrix.

    Parameters:
        input_matrix (NDArray[np.float64]): The input matrix from which columns are randomly sampled.
        output_matrix (NDArray[np.float64]): The output matrix from which columns are randomly sampled.
        num_columns_to_sample (int): The number of columns to randomly sample from the matrices.
        seed (Optional[int]): Seed for the random number generator to ensure reproducibility. Default is None.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: Reduced input and output matrices with the same randomly sampled columns.
    """
    # Check if both matrices have the same number of columns
    if input_matrix.shape[1] != output_matrix.shape[1]:
        raise ValueError("Input and output matrices must have the same number of columns.")

    if num_columns_to_sample > output_matrix.shape[1]:
        raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

    # Set the random seed for reproducibility
    if seed is not None:
        np.random.seed(seed)

    # Randomly select indices
    selected_indices = np.random.choice(output_matrix.shape[1], size=num_columns_to_sample, replace=False)

    # Select the same columns from both matrices
    reduced_input_matrix = input_matrix[:, selected_indices]
    reduced_output_matrix = output_matrix[:, selected_indices]

    return reduced_input_matrix, reduced_output_matrix

def plot_output_matrix(output_matrix):
    for idx in range(output_matrix.shape[1]):  # Loop through each trajectory
        plt.plot(
            output_matrix[0:5*4:4, idx],  # X-coordinates for trajectory
            output_matrix[1:5*4+1:4, idx],  # Y-coordinates for trajectory
            color="tab:green",
            linewidth=0.8,
            label="Training Trajectory" if idx == 0 else None  # Add legend only once
        )
        plt.plot(
            output_matrix[5 * 4::4, idx],  # X-coordinates for trajectory
            output_matrix[5 * 4+1::4, idx],  # Y-coordinates for trajectory
            color="tab:purple",
            linewidth=0.8,
            label="Training Trajectory" if idx == 0 else None  # Add legend only once
        )

def plot_contextual_sampling(output_matrix, output_trajectory, sampled_output_matrix, horizon=1):
    """
    Plot the output trajectory vs selected (sampled) and not selected trajectories in 3D (x, y, z).

    Args:
        output_matrix (ndarray): Full matrix of shape (3*horizon, N), where each column is a trajectory.
        output_trajectory (ndarray): Array of shape (3*horizon,) representing the current trajectory.
        sampled_output_matrix (ndarray): Subset of output_matrix, closest trajectories.
        horizon (int): Number of timesteps in each trajectory.
    """
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot all trajectories in gray
    for i in range(output_matrix.shape[1]):
        traj = output_matrix[:, i].reshape(horizon, 3)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='lightgray', linewidth=0.5, alpha=0.5)

    # Plot selected trajectories in red
    for i in range(sampled_output_matrix.shape[1]):
        traj = sampled_output_matrix[:, i].reshape(horizon, 3)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='red', linewidth=1.0, label='Sampled' if i == 0 else "",
                alpha=0.8)

    # Plot current trajectory in blue
    ax.plot(output_trajectory[0::3], output_trajectory[1::3], output_trajectory[2::3], color='blue', linewidth=2.0,
            label='Current')

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Contextual Sampling Debug Plot")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()