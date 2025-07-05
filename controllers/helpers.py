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
Helper functions for DeePC controller.

Author: Hongrui Zheng, Johannes Betz, Ahmad Amine, Julius Beerwerth
Last Modified: 2025-06-18
"""

import copy
import csv
from typing import Tuple

import numpy as np
from numpy._typing import NDArray


def random_sampling(
        input_matrix_past: NDArray[np.float64],
        output_matrix_past: NDArray[np.float64],
        input_matrix_future: NDArray[np.float64],
        output_matrix_future: NDArray[np.float64],
        num_columns_to_sample: int
) -> (NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]):
    """
    Randomly selects a subset of columns from both the input and output matrices.

    This function ensures that the input and output matrices have the same
    number of columns before performing random sampling. The specified number
    of columns (`num_columns_to_sample`) is selected without replacement from
    both matrices.

    Args:
        input_matrix (NDArray[np.float64]): The input matrix from which columns
            are to be sampled.
        output_matrix (NDArray[np.float64]): The output matrix from which
            corresponding columns are to be sampled.
        num_columns_to_sample (int): The number of columns to sample from both
            matrices. This value must be less than or equal to the number of
            columns in the input and output matrices.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: A tuple containing two
        matrices:
            - The reduced input matrix containing the sampled columns.
            - The reduced output matrix containing the corresponding sampled
              columns.

    Raises:
        ValueError: If the input and output matrices do not have the same number
            of columns.
        ValueError: If `num_columns_to_sample` is greater than the number of
            columns in the matrices.
    """
    # Check if both matrices have the same number of columns
    if input_matrix_past.shape[1] != output_matrix_past.shape[1]:
        raise ValueError("Input and output matrices must have the same number of columns.")
    if input_matrix_future.shape[1] != output_matrix_future.shape[1]:
        raise ValueError("Input and output matrices must have the same number of columns.")

    if num_columns_to_sample > input_matrix_past.shape[1]:
        raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

    # Randomly select indices without leverage scores
    selected_indices = np.random.choice(input_matrix_past.shape[1], size=num_columns_to_sample, replace=False)

    # Select the same columns from both matrices
    sampled_input_matrix_past = input_matrix_past[:, selected_indices]
    sampled_output_matrix_past = output_matrix_past[:, selected_indices]
    sampled_input_matrix_future = input_matrix_future[:, selected_indices]
    sampled_output_matrix_future = output_matrix_future[:, selected_indices]

    return sampled_input_matrix_past, sampled_output_matrix_past, sampled_input_matrix_future, sampled_output_matrix_future


def deterministic_leverage_score_sampling(
        input_matrix_past: NDArray[np.float64],
        output_matrix_past: NDArray[np.float64],
        input_matrix_future: NDArray[np.float64],
        output_matrix_future: NDArray[np.float64],
        num_columns_to_sample: int
) -> (NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]):
    """
    Performs deterministic leverage score sampling on the input and output matrices, reducing their dimensions
    by selecting columns with the largest leverage scores. Leverage scores are computed using Singular Value
    Decomposition (SVD). The selection process ensures that the most important columns according to these scores
    are retained.

    Args:
        input_matrix (NDArray[np.float64]): The input matrix with rows as features and columns as samples.
        output_matrix (NDArray[np.float64]): The output matrix with rows as features and columns as samples,
            aligned with the input_matrix by the number of respective columns.
        num_columns_to_sample (int): The number of columns to be selected based on leverage scores.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: A tuple containing two matrices:
            - The reduced input matrix consisting of the selected columns.
            - The reduced output matrix consisting of the corresponding selected columns.

    Raises:
        ValueError: If the input and output matrices do not have the same number of columns.
        ValueError: If num_columns_to_sample exceeds the number of columns in the matrices.
    """
    # Check if both matrices have the same number of columns
    if input_matrix_past.shape[1] != output_matrix_past.shape[1]:
        raise ValueError("Input and output matrices must have the same number of columns.")
    if input_matrix_future.shape[1] != output_matrix_future.shape[1]:
        raise ValueError("Input and output matrices must have the same number of columns.")

    if num_columns_to_sample > input_matrix_past.shape[1]:
        raise ValueError("num_columns_to_sample cannot be greater than the number of columns in the matrices.")

    matrix = np.vstack([input_matrix_past, output_matrix_past, input_matrix_future, output_matrix_future])

    # Compute leverage scores using SVD on the output matrix
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    leverage_scores = np.sum(Vt ** 2, axis=0)

    # Select the indices of the top columns by leverage score
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
    selected_indices = np.sort(selected_indices)

    # Select the same columns from both matrices
    sampled_input_matrix_past = input_matrix_past[:, selected_indices]
    sampled_output_matrix_past = output_matrix_past[:, selected_indices]
    sampled_input_matrix_future = input_matrix_future[:, selected_indices]
    sampled_output_matrix_future = output_matrix_future[:, selected_indices]

    return sampled_input_matrix_past, sampled_output_matrix_past, sampled_input_matrix_future, sampled_output_matrix_future


def leverage_score_sampling(
        input_matrix: NDArray[np.float64],
        output_matrix: NDArray[np.float64],
        num_columns_to_sample: int
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Samples columns from the input and output matrices based on leverage scores derived from
    the output matrix. Leverage scores are computed using Singular Value Decomposition (SVD)
    of the output matrix, and columns are selected probabilistically according to these
    scores.

    Args:
        input_matrix (NDArray[np.float64]): The input matrix from which columns will be
            sampled.
        output_matrix (NDArray[np.float64]): The output matrix used to compute leverage
            scores and determine the probability distribution for sampling.
        num_columns_to_sample (int): The number of columns to be sampled from the matrices.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: A tuple containing two matrices:
            the reduced input matrix and the reduced output matrix with sampled columns.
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


def normalize_heading_angle(output_matrix):
    """
    Normalizes the heading angles in a given matrix of trajectories. The process involves rotating trajectory
    positions based on a reference heading angle and adjusting each trajectory's heading angle to maintain
    consistency. This normalization ensures compatibility and uniformity in trajectory representation,
    especially when aligning or analyzing different trajectories.

    Args:
        output_matrix (np.ndarray): A matrix where each column represents a trajectory with specific data points
            including x and y positions, as well as heading angles.

    Returns:
        np.ndarray: The updated matrix with normalized heading angles.
    """
    number_of_trajectories = output_matrix.shape[1]
    # fig, ax = plt.subplots()

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:, i]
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

    return output_matrix


def normalize_positions(output_matrix):
    """
    Normalizes the positions in the given output matrix by adjusting the positions of all
    trajectory points relative to a reference position. The reference position is determined
    based on specific indices within each trajectory.

    Args:
        output_matrix: A numpy array where each column represents a trajectory. Each trajectory
            contains position data laid out sequentially in blocks of 4 elements, with the x
            and y positions located at specific indices.

    Returns:
        numpy.ndarray: The modified output matrix where all positions are normalized relative
            to a reference position for each trajectory.
    """
    number_of_trajectories = output_matrix.shape[1]

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:, i]
        reference_x_position = copy.copy(trajectory[16])
        reference_y_position = copy.copy(trajectory[17])

        for j in range(int(len(trajectory) / 4)):
            trajectory[j * 4] = trajectory[j * 4] - reference_x_position
            trajectory[j * 4 + 1] = trajectory[j * 4 + 1] - reference_y_position

    return output_matrix


def make_hankel_matrix(trajectory, subtrajectory_length):
    """
    Creates a Hankel matrix from a given trajectory and specified subtrajectory length. A Hankel matrix is
    constructed to represent overlapping windows (subtrajectories) of a fixed size, extracted from the input
    trajectory. The subtrajectories are flattened and stored as columns of the matrix.

    Args:
        trajectory (np.ndarray): An array representing the input trajectory with shape
            (trajectory_length, number_of_values_per_timestep). The trajectory is assumed to be
            a sequence of observations, where each observation consists of one or more values.
        subtrajectory_length (int): The length of each subtrajectory to be extracted from the input trajectory.
            This determines the size of the window for creating subtrajectories.

    Returns:
        np.ndarray: A 2D array representing the Hankel matrix, where each column corresponds to a flattened
            subtrajectory of the specified length.
    """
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


def make_input_output_matrices(data_matrix, estimation_horizon, prediction_horizon):
    """
    Generates input-output matrices suitable for trajectory-based modeling by converting
    a given data matrix into Hankel matrices. This is achieved by splitting the data
    matrix into input and output components and creating subtrajectories.

    Args:
        data_matrix: The complete data matrix. The first columns represent input variables,
            and the remaining columns represent output variables.
        estimation_horizon: A positive integer representing the time horizon for estimation,
            i.e., the input segment length.
        prediction_horizon: A positive integer representing the time horizon for prediction,
            i.e., the output segment length.

    Returns:
        A tuple containing two elements:
        - input_hankel_matrix: The Hankel matrix representing inputs over sliding
          trajectories of specified length.
        - output_hankel_matrix: The Hankel matrix representing outputs over sliding
          trajectories of specified length.

    """
    # parameters
    number_of_inputs = 2

    # split data into inputs and outputs
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]

    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(input_matrix, subtrajectory_length)
    output_hankel_matrix = make_hankel_matrix(output_matrix, subtrajectory_length)

    return input_hankel_matrix, output_hankel_matrix


def read_data(filename):
    """
    Reads data from a CSV file and returns it as a NumPy array. The function assumes the file uses
    a space (' ') as the delimiter and ignores the first row, which is intended to hold a parameter.

    Args:
        filename (str): The path to the CSV file to be read.

    Returns:
        np.ndarray: A NumPy array containing the data from the file, with each row representing a line
        in the file.
    """
    # Initialize variables to store parameter value and data matrix
    sample_time = None
    data_matrix = []

    # Open the CSV file
    with open(filename, 'r') as csvfile:
        csvreader = csv.reader(csvfile, delimiter=' ')

        # Read the first row to get the parameter value

        # Iterate over the remaining rows and append them to the data matrix
        for row in csvreader:
            data_matrix.append(row)

        data_matrix = np.array(data_matrix)

    return data_matrix


def denormalize_trajectory(trajectory, pose):
    """
    Denormalizes a trajectory based on a given pose by applying translation and rotation.

    The function adjusts the input trajectory by aligning its position data with the provided
    pose. This involves translating the trajectory by the origin coordinates of the pose and
    rotating it by the pose's rotation angle. The trajectory's angles are also adjusted
    based on the pose's angle while leaving other trajectory data unchanged.

    Args:
        trajectory: A numpy array representing a trajectory, which consists of multiple
            components. It includes position data (x, y), additional data (e.g., z), and
            angle data (e.g., yaw, heading).
        pose: A numpy array containing the pose data (x, y, z, yaw), including the origin
            (x, y), the z value, and the rotation angle (yaw) to align the trajectory.

    Returns:
        numpy.ndarray: The denormalized trajectory, where the position data has been
        translated and rotated, and the trajectory angles have been adjusted. Other parts
        of the trajectory remain unchanged.
    """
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


def normalize_trajectory(trajectory, pose):
    """
    Normalize a trajectory by adjusting its position and orientation relative
    to a given pose. This method ensures that the trajectory's positions are
    translated and rotated based on the given pose to align with a normalized
    reference frame. The angles in the trajectory are also adjusted within
    the range of [-π, π].

    Args:
        trajectory: A numpy array representing the trajectory data where the
            rows indicate different attributes of the trajectory (e.g., x, y,
            optional z, and orientation).
        pose: A numpy array representing the pose, consisting of at least
            (x, y, optional z, and orientation). The pose is used to normalize
            the trajectory.

    Returns:
        numpy.ndarray: A normalized trajectory with the same structure as the
            input trajectory, but transformed relative to the given pose.
    """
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


def get_nparray_from_matrix(x):
    """
    Converts a 2D matrix into a 1D numpy array by flattening.

    This function accepts a 2D matrix and returns its flattened 1D numpy array
    representation. The input matrix should be provided in typical Python nested
    list format, and it will be converted into a numpy array using numpy's array
    and flatten operations.

    Args:
        x: The 2D matrix in the form of a nested list to be flattened into a 1D
            numpy array.

    Returns:
        numpy.ndarray: A flattened 1D numpy array.
    """
    return np.array(x).flatten()


def normalize_angle(angle):
    """
    Normalizes an angle to be within the range of [-π, π].

    This function ensures that an angle is wrapped to fall within the
    interval [-π, π]. It modifies angles exceeding π or less than -π
    to their equivalent within this range.

    Args:
        angle: The input angle in radians.

    Returns:
        The normalized angle in radians within the range [-π, π].
    """
    if angle > np.pi:
        return angle - 2 * np.pi
    elif angle < -np.pi:
        return angle + 2 * np.pi
    return angle
