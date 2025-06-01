import copy
import csv
from typing import Tuple

import numpy as np
from numpy._typing import NDArray


def random_sampling(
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
    leverage_scores = np.sum(Vt ** 2, axis=0)

    # Select the indices of the top columns by leverage score
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
    selected_indices = np.sort(selected_indices)
    #print(selected_indices)

    # Select the columns for both input_matrix and output_matrix
    reduced_input_matrix = input_matrix[:, selected_indices]
    reduced_output_matrix = output_matrix[:, selected_indices]

    return reduced_input_matrix, reduced_output_matrix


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


def normalize_positions(output_matrix):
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


def make_hankel_matrix(trajectory, subtrajectory_length):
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
    # parameters
    number_of_inputs = 2
    number_of_outputs = 4

    # split data into inputs and outputs
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]

    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(input_matrix, subtrajectory_length)
    output_hankel_matrix = make_hankel_matrix(output_matrix, subtrajectory_length)

    return input_hankel_matrix, output_hankel_matrix


def read_data(filename):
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


def denormalize_trajectory(trajectory, pose):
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
    return np.array(x).flatten()


def normalize_angle(angle):
    """Normalize angle to range [-π, π]."""
    if angle > np.pi:
        return angle - 2 * np.pi
    elif angle < -np.pi:
        return angle + 2 * np.pi
    return angle
