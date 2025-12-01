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

import copy
import csv
from dtaidistance import dtw
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from typing import Tuple


def compute_state_space_distance(
    trajectory: np.ndarray,
    trajectory_matrix: np.ndarray,
) -> np.ndarray:
    """
    Calculates the normalized Euclidean distance between a current trajectory
    (initial inputs + initial outputs) and a matrix of training trajectories.

    Args:
        initial_inputs (np.ndarray): The initial input trajectory of shape (T
        * m,).
        initial_outputs (np.ndarray): The initial output trajectory of shape
        (T * p,).
        input_matrix_past (np.ndarray): The past input trajectories of shape
        (T * m, N),
                                        where N is the number of past
                                        trajectories.
        output_matrix_past (np.ndarray): The past output trajectories of shape
        (T * p, N).

    Returns:
        np.ndarray: The normalized Euclidean distances to each past trajectory
        (shape (N,)).
    """

    # Ensure shape consistency
    if trajectory.ndim != 1:
        raise ValueError("Trajectory be 1D arrays.")
    if trajectory_matrix.ndim != 2:
        raise ValueError("Trajectory matrix must be 2D array.")
    if trajectory.shape[0] != trajectory_matrix.shape[0]:
        raise ValueError(
            "Trajectory must match the first dimension of the \
            trajectory matrix."
        )

    # print(future_outputs)

    # Compute standard deviation across all past trajectories for normalization
    std_dev = np.std(trajectory_matrix, axis=1, ddof=1)
    std_dev[std_dev == 0] = 1  # Prevent division by zero

    # Compute the normalized Euclidean distance
    # distances = np.sqrt(
    #    np.sum(
    # ((input_matrix_past - initial_inputs[:, np.newaxis]) /
    # std_dev_inputs_past[:, np.newaxis]) ** 2,
    #        axis=0)
    # )
    distances = np.sqrt(
        np.sum(
            (
                (trajectory_matrix - trajectory[:, np.newaxis])
                / (std_dev[:, np.newaxis]  + 1e-8)
            )
            ** 2,
            axis=0,
        )
    )

    return distances


def calculate_velocity_distance(
    current_trajectory: np.ndarray, training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates the average state-space distance between a current trajectory
    and a matrix of training trajectories stored as columns.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T *
        d,).
        training_data_matrix (np.ndarray): The training data matrix of shape
        (T * d, N),
                                           where N is the number of training trajectories.

    Returns:
        float: The average state-space distance.
    """
    # Ensure type safety for input arrays
    if current_trajectory.ndim != 1:
        raise ValueError(
            "Current trajectory must be a 1D array of shape (T * d,)."
        )
    if training_data_matrix.ndim != 2:
        raise ValueError(
            "Training data matrix must be a 2D array of shape (T * d, N)."
        )
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError(
            "Trajectory length (T * d) must match the first dimension of training data matrix."
        )

    # Compute the Euclidean distance between the current trajectory and each training trajectory
    distances = np.linalg.norm(
        training_data_matrix[2::5, :] - current_trajectory[2::5, np.newaxis],
        axis=0,
    )

    # Return the average distance across all training trajectories
    return distances


def calculate_distance_percentiles(
    current_trajectory: np.ndarray, training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates the average state-space distance between a current trajectory
    and a matrix of training trajectories stored as columns.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T *
        d,).
        training_data_matrix (np.ndarray): The training data matrix of shape
        (T * d, N),
                                           where N is the number of training trajectories.

    Returns:
        float: The average state-space distance.
    """
    # Ensure type safety for input arrays
    if current_trajectory.ndim != 1:
        raise ValueError(
            "Current trajectory must be a 1D array of shape (T * d,)."
        )
    if training_data_matrix.ndim != 2:
        raise ValueError(
            "Training data matrix must be a 2D array of shape (T * d, N)."
        )
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError(
            "Trajectory length (T * d) must match the first \
            dimension of training data matrix."
        )

    # Compute the Euclidean distance between the current trajectory and each training trajectory
    distances = np.linalg.norm(
        training_data_matrix - current_trajectory[:, np.newaxis], axis=0
    )

    # Return the average distance across all training trajectories
    return (
        float(np.percentile(distances, 25)),
        float(np.percentile(distances, 50)),
        float(np.percentile(distances, 75)),
    )


def calculate_dtw_distance(
    current_trajectory: np.ndarray, training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Calculates DTW-based distances between a current trajectory and training
    trajectories.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T *
        d,).
        training_data_matrix (np.ndarray): The training data matrix of shape (T * d, N).

    Returns:
        float: Average DTW distance, variance, and standard deviation.
    """
    distances = []
    for i in range(training_data_matrix.shape[1]):
        training_trajectory = training_data_matrix[:, i].reshape(-1, 1)
        distance = dtw.distance(
            current_trajectory.reshape(-1, 1), training_trajectory
        )
        distances.append(distance)

    distances = np.array(distances)
    return (
        float(np.mean(distances)),
        float(np.var(distances)),
        float(np.std(distances)),
    )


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
    curvature = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2) ** (3 / 2)

    # Handle division by zero for straight lines
    curvature[np.isnan(curvature)] = 0

    return curvature


def compute_curvature_distance(
    current_trajectory: np.ndarray, training_data_matrix: np.ndarray
) -> Tuple[float, float, float]:
    """
    Computes the curvature distance between a trajectory and a set of training
    trajectories.

    Args:
        current_trajectory (np.ndarray): The current trajectory of shape (T, 2),
        where T is the number of time steps.
        training_data_matrix (np.ndarray): Training trajectories of shape (N,
        T, 2),
                                           where N is the number of trajectories.

    Returns:
        np.ndarray, variance, and standard deviation of the curvature distances.
    """
    # Compute curvature for the current trajectory
    T = int(copy.deepcopy(current_trajectory).shape[0] / 4)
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
        distance = np.linalg.norm(
            test_curvature[:min_length] - training_curvature[:min_length]
        )
        distances.append(distance)

    # Convert to numpy array for statistical operations
    distances = np.array(distances)

    # Return mean, variance, and standard deviation
    return distances


def contextual_sampling(
    output_matrix_past: np.ndarray,
    output_matrix_future: np.ndarray,
    initial_outputs: np.ndarray,
    reference_future: np.ndarray,
    num_samples: int,
    weight_matrix: np.ndarray = None,
    debug: bool = False,
) -> np.ndarray:
    """
    Contextual sampling combining past matching and weighted future matching.

    Args:
      output_matrix_past: shape (m * T_ini, N), stacked past output segments
      output_matrix_future: shape (m * Np, N), stacked future output segments
      initial_outputs: shape (m * T_ini,), current history window
      reference_future: shape (m * Np,), desired future trajectory
      num_samples: number of trajectories to select
      weight_matrix: (m, m) diagonal weight matrix for future outputs
      (optional)
      debug: if True, can plot or log sample diagnostics (requires plot utility)

    Returns:
      indices: array of length num_samples of selected columns from the matrices
    """
    # Basic dimensional checks
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    assert N == N2, "Mismatched column count between past and future"

    # Check consistent shape assumptions
    assert Dp % initial_outputs.shape[0] == 0, "Past-horizon mismatch"
    assert Df % reference_future.shape[0] == 0, "Future-horizon mismatch"

    # Compute distances on past (unweighted)
    diffs_p = output_matrix_past - initial_outputs[:, None]  # shape (Dp, N)
    dists_p = np.linalg.norm(diffs_p, axis=0)  # shape (N,)

    # Compute weighted distances on future
    if weight_matrix is None:
        # uniform weights if none provided and future reference given
        weights = np.ones(Df)
    else:
        assert weight_matrix.shape == (
            weight_matrix.shape[0],
            weight_matrix.shape[0],
        ), "W must be square"
        channel_weights = np.diag(weight_matrix)
        Tp = reference_future.shape[0] // channel_weights.shape[0]
        weights = np.tile(channel_weights, Tp)  # shape (Df,)
    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[
        :, None
    ]
    dists_f = np.linalg.norm(diffs_f, axis=0)

    # Combine metrics: normalized, then sum
    dists_p_norm = (dists_p - np.mean(dists_p)) / (np.std(dists_p) + 1e-8)
    dists_f_norm = (dists_f - np.mean(dists_f)) / (np.std(dists_f) + 1e-8)
    combined = dists_p_norm + dists_f_norm

    indices = np.argsort(combined)[:num_samples]

    if debug:
        pass
        # For debug: optionally visualize past/future closeness or log
        # print("Selected indices:", indices)
        # Optionally call plotting utilities:
        # plot_contextual_sampling(...)

    return indices

def probabilistic_contextual_sampling(
    output_matrix_past: np.ndarray,
    output_matrix_future: np.ndarray,
    initial_outputs: np.ndarray,
    reference_future: np.ndarray,
    num_samples: int,
    seed: int = 0,
    weight_matrix: np.ndarray = None,
    debug: bool = False,
) -> np.ndarray:
    """
    Probabilistic contextual sampling: low-distance trajectories have higher chance.

    Args:
      output_matrix_past: shape (m * T_ini, N), stacked past output segments
      output_matrix_future: shape (m * Np, N), stacked future output segments
      initial_outputs: shape (m * T_ini,), current history window
      reference_future: shape (m * Np,), desired future trajectory
      num_samples: number of trajectories to select
      weight_matrix: (m, m) diagonal weight matrix for future outputs (optional)
      debug: if True, optionally log details

    Returns:
      indices: array of length num_samples with selected trajectory indices
    """
    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    assert N == N2, "Mismatched column count between past and future"
    assert Dp % initial_outputs.shape[0] == 0, "Past-horizon mismatch"
    assert Df % reference_future.shape[0] == 0, "Future-horizon mismatch"

    # Past distances
    diffs_p = output_matrix_past - initial_outputs[:, None]
    dists_p = np.linalg.norm(diffs_p, axis=0)  # shape (N,)

    # Future distances (weighted)
    if weight_matrix is None:
        weights = np.ones(Df)
    else:
        assert weight_matrix.shape[0] == weight_matrix.shape[1], "Weight matrix must be square"
        channel_weights = np.diag(weight_matrix)
        Tp = reference_future.shape[0] // channel_weights.shape[0]
        weights = np.tile(channel_weights, Tp)  # shape (Df,)

    diffs_f = (output_matrix_future - reference_future[:, None]) * weights[:, None]
    dists_f = np.linalg.norm(diffs_f, axis=0)  # shape (N,)

    # Normalize and combine
    dists_p_norm = (dists_p - np.mean(dists_p)) / (np.std(dists_p) + 1e-8)
    dists_f_norm = (dists_f - np.mean(dists_f)) / (np.std(dists_f) + 1e-8)
    combined = dists_p_norm + dists_f_norm  # shape (N,)

    # Convert distances to probabilities: softmin
    temperature = 1.0
    probs = np.exp(-combined / temperature)
    probs /= np.sum(probs)

    # Sample without replacement using the probabilities
    rng = np.random.default_rng(seed)  # you can pass a seed for reproducibility
    indices = rng.choice(N, size=num_samples, replace=False, p=probs)

    if debug:
        print(f"Probabilities (top 5): {np.sort(probs)[-5:]}")
        print(f"Selected indices: {indices}")

    return indices

def leverage_score_sampling(
    matrix: NDArray[np.float64],
    num_columns_to_sample: int,
) -> (list
):
    """
    Performs deterministic leverage score sampling on the input and output matrices,
    reducing their dimensions
    by selecting columns with the largest leverage scores. Leverage scores are
    computed using Singular Value
    Decomposition (SVD). The selection process ensures that the most important
    columns according to these scores
    are retained.

    Args:
        input_matrix (NDArray[np.float64]): The input matrix with rows as
        features and columns as samples.
        output_matrix (NDArray[np.float64]): The output matrix with rows as
        features and columns as samples,
            aligned with the input_matrix by the number of respective columns.
        num_columns_to_sample (int): The number of columns to be selected
        based on leverage scores.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: A tuple containing two matrices:
            - The reduced input matrix consisting of the selected columns.
            - The reduced output matrix consisting of the corresponding
            selected columns.

    Raises:
        ValueError: If the input and output matrices do not have the same number of columns.
        ValueError: If num_columns_to_sample exceeds the number of columns in the matrices.
    """
    # Compute leverage scores using SVD on the output matrix
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    leverage_scores = np.sum(Vt**2, axis=0)

    # Select the indices of the top columns by leverage score
    selected_indices = np.argsort(leverage_scores)[-num_columns_to_sample:]
    selected_indices = np.sort(selected_indices)

    return selected_indices


def probabilistic_leverage_score_sampling(
    matrix: NDArray[np.float64],
    num_columns_to_sample: int,
    seed: int = 0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Perform leverage score sampling to select a subset of columns from
    input_matrix and output_matrix
    based on leverage scores calculated from the output_matrix.

    Parameters:
        input_matrix (NDArray[np.float64]): The input matrix from which
        corresponding columns are sampled.
        output_matrix (NDArray[np.float64]): The output matrix used to calculate
        leverage scores for sampling.
        num_columns_to_sample (int): The number of columns to sample from the matrices.

    Returns:
        Tuple[NDArray[np.float64], NDArray[np.float64]]: Reduced input and output matrices
        with the same sampled columns.
    """
    D, N = matrix.shape

    # Step 1: Compute leverage scores using SVD on the output_matrix
    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    leverage_scores = np.sum(
        Vt**2, axis=0
    )  # Sum of squared rows of Vt for leverage scores

    # Step 2: Normalize leverage scores to form a probability distribution
    probabilities = leverage_scores / (np.sum(leverage_scores) + 1e-8)

    # Step 3: Sample indices based on leverage scores
    rng = np.random.default_rng(seed)  # you can pass a seed for reproducibility
    indices = rng.choice(N, size=num_columns_to_sample, replace=False, p=probabilities)

    return indices


def plot_output_matrix(output_matrix):
    for idx in range(output_matrix.shape[1]):  # Loop through each trajectory
        plt.plot(
            output_matrix[0:5*4:4, idx],  # X-coordinates for trajectory
            output_matrix[
                1:5*4+1:4, idx
            ],  # Y-coordinates for trajectory
            color="tab:green",
            linewidth=0.8,
            label=(
                "Training Trajectory" if idx == 0 else None
            ),  # Add legend only once
        )
        plt.plot(
            output_matrix[5*4::4, idx],  # X-coordinates for trajectory
            output_matrix[5*4+1::4, idx],  # Y-coordinates for trajectory
            color="tab:purple",
            linewidth=0.8,
            label=(
                "Training Trajectory" if idx == 0 else None
            ),  # Add legend only once
        )

def plot_selected_trajectories(
    output_matrix_past: np.ndarray,
    output_matrix_future: np.ndarray,
    initial_outputs: np.ndarray,
    reference_future: np.ndarray,
    selected_indices: np.ndarray,
    num_outputs: int,
    output_dims=(0, 1),
    dim_labels=None,
    ax=None,
):
    """
    Plot initial outputs, reference trajectory, all candidate trajectories,
    and the selected trajectories in the specified output dimensions.

    Args:
      output_matrix_past: shape (m * T_ini, N), stacked past output segments
      output_matrix_future: shape (m * Np, N), stacked future output segments
      initial_outputs: shape (m * T_ini,), current history window
      reference_future: shape (m * Np,), desired future trajectory
      selected_indices: array-like of trajectory indices selected by
                       probabilistic_contextual_sampling
      num_outputs: m, number of output channels (e.g. 3 for x,y,z or 4 for x,y,v,psi)
      output_dims: tuple/list of indices of outputs to plot, e.g. (0,1), (0,2), or (0,1,2)
      dim_labels: optional list/tuple of axis labels corresponding to output_dims.
                  If None, labels are generated as y[i].
      ax: optional matplotlib Axes object. If None, a new figure/axes is created.

    Returns:
      ax: the matplotlib Axes object used for plotting.
    """
    output_dims = tuple(output_dims)
    if len(output_dims) not in (2, 3):
        raise ValueError("output_dims must have length 2 (2D) or 3 (3D).")

    selected_indices = np.asarray(selected_indices, dtype=int)

    Dp, N = output_matrix_past.shape
    Df, N2 = output_matrix_future.shape
    assert N == N2, "Mismatched column count between past and future."

    # Infer horizons
    assert initial_outputs.shape[0] % num_outputs == 0, "initial_outputs not compatible with num_outputs."
    assert reference_future.shape[0] % num_outputs == 0, "reference_future not compatible with num_outputs."

    T_ini = initial_outputs.shape[0] // num_outputs
    Np = reference_future.shape[0] // num_outputs

    # Reshape into (time, m)
    init_hist = initial_outputs.reshape(T_ini, num_outputs)     # past window
    ref_future = reference_future.reshape(Np, num_outputs)      # desired future

    # Coordinates for initial and reference in selected dimensions
    init_coords = init_hist[:, output_dims]
    ref_coords = ref_future[:, output_dims]

    # Create axes if needed
    if ax is None:
        if len(output_dims) == 3:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig, ax = plt.subplots()

    # Axis labels
    if dim_labels is None:
        dim_labels = [f"y[{d}]" for d in output_dims]
    else:
        if len(dim_labels) != len(output_dims):
            raise ValueError("dim_labels must have the same length as output_dims.")

    # Colors
    color_all = "lightgray"    # non-selected
    color_sel = "#1E88E5"     # selected
    color_init = "#D81B60"  # initial history
    color_ref = "#D81B60"      # reference future

    # Prepare mask for unselected trajectories so we don't draw selected ones twice
    mask_unselected = np.ones(N, dtype=bool)
    mask_unselected[selected_indices] = False

    # Plot all NON-selected trajectories (faint, single color)
    for j in np.where(mask_unselected)[0]:
        past_j = output_matrix_past[:, j].reshape(T_ini, num_outputs)
        future_j = output_matrix_future[:, j].reshape(Np, num_outputs)
        traj_j = np.vstack([past_j, future_j])  # (T_ini + Np, m)

        coords = traj_j[:, output_dims]
        if len(output_dims) == 3:
            ax.plot(
                coords[:, 0], coords[:, 1], coords[:, 2],
                linewidth=0.5, alpha=0.3, color=color_all
            )
        else:
            ax.plot(
                coords[:, 0], coords[:, 1],
                linewidth=0.5, alpha=0.3, color=color_all
            )

    # Plot selected trajectories (highlighted, different color)
    for k, j in enumerate(selected_indices):
        past_j = output_matrix_past[:, j].reshape(T_ini, num_outputs)
        future_j = output_matrix_future[:, j].reshape(Np, num_outputs)
        traj_j = np.vstack([past_j, future_j])

        coords = traj_j[:, output_dims]
        label = "selected" if k == 0 else None
        if len(output_dims) == 3:
            ax.plot(
                coords[:, 0], coords[:, 1], coords[:, 2],
                linewidth=2.0, alpha=0.9, color=color_sel, label=label
            )
        else:
            ax.plot(
                coords[:, 0], coords[:, 1],
                linewidth=2.0, alpha=0.9, color=color_sel, label=label
            )

    # Plot initial history as its own trajectory
    if len(output_dims) == 3:
        ax.plot(
            init_coords[:, 0], init_coords[:, 1], init_coords[:, 2],
            linewidth=2.0, linestyle="-", color=color_init, label="initial outputs"
        )
        # Plot reference future as a separate trajectory
        ax.plot(
            ref_coords[:, 0], ref_coords[:, 1], ref_coords[:, 2],
            linewidth=2.0, linestyle="--", color=color_ref, label="reference outputs"
        )

    else:
        ax.plot(
            init_coords[:, 0], init_coords[:, 1],
            linewidth=2.0, linestyle="-", color=color_init, label="initial outputs"
        )
        ax.plot(
            ref_coords[:, 0], ref_coords[:, 1],
            linewidth=2.0, linestyle="--", color=color_ref, label="reference outputs"
        )

    # Labels & legend
    ax.set_xlabel(dim_labels[0])
    ax.set_ylabel(dim_labels[1])
    if len(output_dims) == 3:
        ax.set_zlabel(dim_labels[2])

    ax.set_title("Contextual trajectories in output space")
    ax.legend()

    return ax


def plot_contextual_sampling(
    output_matrix,
    output_trajectory,
    sampled_output_matrix,
    horizon=9,
    num_outputs=6,
):
    """
    Plot the output trajectory vs selected (sampled) and not selected trajectories in 3D (x, y, z).

    Args:
        output_matrix (ndarray): Full matrix of shape (3*horizon, N), where
        each column is a trajectory.
        output_trajectory (ndarray): Array of shape (3*horizon,) representing the current
        trajectory.
        sampled_output_matrix (ndarray): Subset of output_matrix, closest trajectories.
        horizon (int): Number of timesteps in each trajectory.
    """

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Plot all trajectories in gray
    for i in range(output_matrix.shape[1]):
        traj = output_matrix[:, i].reshape(horizon, num_outputs)
        ax.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            color="lightgray",
            linewidth=0.5,
            alpha=0.5,
        )

    # Plot selected trajectories in red
    for i in range(sampled_output_matrix.shape[1]):
        traj = sampled_output_matrix[:, i].reshape(horizon, num_outputs)
        ax.plot(
            traj[:, 0],
            traj[:, 1],
            traj[:, 2],
            color="red",
            linewidth=1.0,
            label="Sampled" if i == 0 else "",
            alpha=0.8,
        )

    # Plot current trajectory in blue
    ax.plot(
        output_trajectory[0::num_outputs],
        output_trajectory[1::num_outputs],
        output_trajectory[2::num_outputs],
        color="blue",
        linewidth=2.0,
        label="Current",
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Contextual Sampling Debug Plot")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def make_hankel_matrix(trajectory, subtrajectory_length):
    """
    Creates a Hankel matrix from a given trajectory and specified
    subtrajectory length. A Hankel matrix is
    constructed to represent overlapping windows (subtrajectories) of a fixed
    size, extracted from the input
    trajectory. The subtrajectories are flattened and stored as columns of the
    matrix.

    Args:
        trajectory (np.ndarray): An array representing the input trajectory
        with shape
            (trajectory_length, number_of_values_per_timestep). The trajectory
            is assumed to be
            a sequence of observations, where each observation consists of one or more values.
        subtrajectory_length (int): The length of each subtrajectory to be
        extracted from the input trajectory.
            This determines the size of the window for creating subtrajectories.

    Returns:
        np.ndarray: A 2D array representing the Hankel matrix, where each column corresponds to a
        flattened
            subtrajectory of the specified length.
    """
    # Define parameters
    trajectory_length = trajectory.shape[0]  # Length of long trajectory
    number_of_values_per_timestep = trajectory.shape[
        1
    ]  # number of values per timestep, e.g. number of inputs and outputs
    number_of_subtrajectories = trajectory_length - subtrajectory_length + 1

    # Create an empty matrix to hold subtrajectories
    hankel_matrix = np.zeros(
        (
            subtrajectory_length * number_of_values_per_timestep,
            number_of_subtrajectories,
        )
    )

    for i in range(number_of_subtrajectories):
        hankel_matrix[:, i] = trajectory[
            i:i + subtrajectory_length, :
        ].flatten("C")

    return hankel_matrix


def make_input_output_matrices(
    data_matrix, estimation_horizon, prediction_horizon, number_of_inputs
):
    """
    Generates input-output matrices suitable for trajectory-based modeling by
    converting
    a given data matrix into Hankel matrices. This is achieved by splitting
    the data
    matrix into input and output components and creating subtrajectories.

    Args:
        data_matrix: The complete data matrix. The first columns represent
        input variables,
            and the remaining columns represent output variables.
        estimation_horizon: A positive integer representing the time horizon for estimation,
            i.e., the input segment length.
        prediction_horizon: A positive integer representing the time horizon
        for prediction,
            i.e., the output segment length.

    Returns:
        A tuple containing two elements:
        - input_hankel_matrix: The Hankel matrix representing inputs over
        sliding
          trajectories of specified length.
        - output_hankel_matrix: The Hankel matrix representing outputs over sliding
          trajectories of specified length.

    """

    # split data into inputs and outputs
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]

    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(
        input_matrix, subtrajectory_length
    )
    output_hankel_matrix = make_hankel_matrix(
        output_matrix, subtrajectory_length
    )

    return input_hankel_matrix, output_hankel_matrix


def make_control_affine_input_output_matrices(
    data_matrix, estimation_horizon, prediction_horizon, number_of_inputs
):
    """
    Converts absolute input/output data to (Δu, [y, u]) format.

    input_matrix: shape (T, m) — absolute inputs u_k
    output_matrix: shape (T, p) — outputs y_k

    Returns:
        delta_u: shape (T-1, m)
        extended_output: shape (T-1, p + m)
    """

    # split data into inputs and outputs
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]

    # Ensure input/output lengths match
    assert (
        input_matrix.shape[0] == output_matrix.shape[0]
    ), "Mismatched time steps"

    # Compute Δu
    incremental_input_matrix = (
        input_matrix[1:] - input_matrix[:-1]
    )  # shape (T-1, m)

    # Create extended output vector [y_k, u_k]
    extended_output_matrix = np.hstack(
        [output_matrix[1:], input_matrix[1:]]
    )  # shape (T-1, p + m)

    subtrajectory_length = estimation_horizon + prediction_horizon

    incremental_input_hankel_matrix = make_hankel_matrix(
        incremental_input_matrix, subtrajectory_length
    )
    extended_output_hankel_matrix = make_hankel_matrix(
        extended_output_matrix, subtrajectory_length
    )

    return incremental_input_hankel_matrix, extended_output_hankel_matrix


def read_data(filename):
    """
    Reads data from a CSV file and returns it as a NumPy array. The function assumes the file uses
    a space (' ') as the delimiter and ignores the first row, which is
    intended to hold a parameter.

    Args:
        filename (str): The path to the CSV file to be read.

    Returns:
        np.ndarray: A NumPy array containing the data from the file, with each row
        representing a line
        in the file.
    """
    # Initialize variables to store parameter value and data matrix
    data_matrix = []

    # Open the CSV file
    with open(filename, "r") as csvfile:
        csvreader = csv.reader(csvfile, delimiter=" ")

        # Read the first row to get the parameter value

        # Iterate over the remaining rows and append them to the data matrix
        for row in csvreader:
            data_matrix.append(row)

        data_matrix = np.array(data_matrix, dtype=float)

    return data_matrix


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


def random_sampling(
    matrix: NDArray[np.float64],
    num_columns_to_sample: int,
    seed: int = 0,
) -> (
    NDArray[np.float64],
):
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

    # Randomly select indices
    N = matrix.shape[1]

    rng = np.random.default_rng(seed)
    indices = rng.choice(N, size=num_columns_to_sample, replace=False)

    return (
        indices
    )

def normalize_data(
    input_matrix, output_matrix, init_horizon, num_inputs, num_outputs
):
    input_mean = np.zeros(num_inputs)
    input_std = np.ones(num_inputs)
    output_mean = np.zeros(num_outputs)
    output_std = np.ones(num_outputs)
    for i in range(num_inputs):
        input_mean[i] = np.mean(input_matrix[i::num_inputs, :])
        input_std[i] = np.std(input_matrix[i::num_inputs, :])
        input_matrix[i::num_inputs, :] = (
            input_matrix[i::num_inputs, :] - input_mean[i]
        ) / (input_std[i] + 1e-8)
    for i in range(num_outputs):
        output_mean[i] = np.mean(output_matrix[i::num_outputs, :])
        output_std[i] = np.std(output_matrix[i::num_outputs, :])
        output_matrix[i::num_outputs, :] = (
            output_matrix[i::num_outputs, :] - output_mean[i]
        ) / (output_std[i] + 1e-8)

    return (
        input_matrix,
        output_matrix,
        input_mean,
        input_std,
        output_mean,
        output_std,
    )


def normalize_affine_data(
    input_matrix, output_matrix, init_horizon, num_inputs, num_outputs
):
    true_num_outputs = num_outputs - num_inputs
    input_mean = np.zeros(num_inputs)
    input_std = np.ones(num_inputs)
    output_mean = np.zeros(num_outputs)
    output_std = np.ones(num_outputs)
    for i in range(num_inputs):
        input_mean[i] = np.mean(
            output_matrix[true_num_outputs + i::num_outputs, :]
        )
        input_std[i] = np.std(
            output_matrix[true_num_outputs + i::num_outputs, :]
        )
        input_matrix[i::num_inputs, :] = (
            input_matrix[i::num_inputs, :] - input_mean[i]
        ) / (input_std[i] + 1e-8)
    for i in range(num_outputs):
        output_mean[i] = np.mean(output_matrix[i::num_outputs, :])
        output_std[i] = np.std(output_matrix[i::num_outputs, :])
        output_matrix[i::num_outputs, :] = (
            output_matrix[i::num_outputs, :] - output_mean[i]
        ) / (output_std[i] + 1e-8)

    return (
        input_matrix,
        output_matrix,
        input_mean,
        input_std,
        output_mean,
        output_std,
    )


def normalize_inputs(inputs, mean, std, num_inputs):
    for i in range(num_inputs):
        inputs[i::num_inputs] = (inputs[i::num_inputs] - mean[i]) / (std[i] + 1e-8)
    return inputs


def normalize_outputs(outputs, mean, std, num_outputs):
    # Normalize position data (x, y) with translation and rotation
    for i in range(num_outputs):
        outputs[i] = (outputs[i] - mean[i]) / (std[i] + 1e-8)

    # Return the normalized trajectory
    return outputs


def denormalize_inputs(inputs, mean, std, num_inputs):
    for i in range(num_inputs):
        inputs[i] = (inputs[i] * std[i]) + mean[i]

    return inputs


def denormalize_outputs(outputs, mean, std, num_outputs):
    # Normalize position data (x, y) with translation and rotation
    for i in range(num_outputs):
        outputs[i] = (outputs[i] * std[i]) + mean[i]

    # Return the normalized trajectory
    return outputs

def condition_number(A, tol=0.0):
    """
    Compute the 2-norm condition number of matrix A.
    Returns +inf if the matrix is (nearly) singular.

    Args:
        A : np.ndarray, shape (m, n)
        tol : float, optional threshold for smallest singular value,
              below which we treat the matrix as singular

    Returns:
        cond : float
    """
    # Compute singular values
    s = np.linalg.svd(A, compute_uv=False)
    sigma_max = s[0]
    sigma_min = s[-1]

    if tol > 0.0 and sigma_min < tol:
        return np.inf

    # If sigma_min is zero (or extremely small), condition number is infinite
    if sigma_min == 0:
        return np.inf

    return sigma_max / sigma_min