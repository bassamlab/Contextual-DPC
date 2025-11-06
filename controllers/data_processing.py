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
import datetime
import hashlib
import yaml

from dtaidistance import dtw
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from typing import Tuple, Optional, List, Union
import os
import pandas as pd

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

def leverage_score_sampling(
    input_matrix: NDArray[np.float64],
    output_matrix: NDArray[np.float64],
    num_columns_to_sample: int,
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
    # Check if both matrices have the same number of columns
    if input_matrix.shape[1] != output_matrix.shape[1]:
        raise ValueError(
            "Input and output matrices must have the same number of columns."
        )

    # Check if num_columns_to_sample is valid
    if num_columns_to_sample > output_matrix.shape[1]:
        raise ValueError(
            "num_columns_to_sample cannot be greater than the number of columns in the matrices."
        )

    # Step 1: Compute leverage scores using SVD on the output_matrix
    U, s, Vt = np.linalg.svd(output_matrix, full_matrices=False)
    leverage_scores = np.sum(
        Vt**2, axis=0
    )  # Sum of squared rows of Vt for leverage scores

    # Step 2: Normalize leverage scores to form a probability distribution
    probabilities = leverage_scores / (np.sum(leverage_scores) + 1e-8)

    # Step 3: Sample indices based on leverage scores
    selected_indices = np.random.choice(
        output_matrix.shape[1],
        size=num_columns_to_sample,
        replace=False,
        p=probabilities,
    )

    # Step 4: Select the same columns from both matrices based on sampled indices
    reduced_input_matrix = input_matrix[:, selected_indices]
    reduced_output_matrix = output_matrix[:, selected_indices]

    return reduced_input_matrix, reduced_output_matrix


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

def get_hash(obj):
    # Hash config for data versioning -- flexible for dict, str, whatever
    return hashlib.sha1(repr(obj).encode('utf-8')).hexdigest()[:10]

def get_hash(obj):
    """Hash config for reproducibility."""
    return hashlib.sha1(repr(obj).encode('utf-8')).hexdigest()[:10]

def preprocess_data(
    raw_data: np.ndarray,
    config: dict,
    *,
    save_paths: dict = None,
    verbose: bool = False,
) -> tuple:
    """
    Preprocess raw drone data with config from run_config['controller'] block.

    Args:
        raw_data: np.ndarray, shape (N, M), full data (e.g., loaded from npy)
        config: dict or OmegaConf, full run_config
        save_paths: Optional dict {"npy": ..., "yaml": ...} to write outputs
        verbose: If True, print step info

    Returns:
        processed_data: dict with keys: input_matrix, output_matrix, normalization_stats, ...
        log: log dictionary
    """
    # -- Extract processing config from run_config
    controller = config["controller"]
    num_inputs = int(controller["num_inputs"])
    num_outputs = int(controller["num_outputs"])
    pred_horizon = int(controller["prediction_horizon"])
    init_horizon = int(controller["initialization_horizon"])
    normalization = bool(controller.get("normalization", False))
    alignment = bool(controller.get("alignment.value", False))
    control_affine = bool(controller.get("control_affine", False))

    # --- Logging/result dicts
    log = {
        "timestamp": str(datetime.datetime.utcnow().isoformat()),
        "pipeline": [],
        "params": {
            "num_inputs": num_inputs,
            "num_outputs": num_outputs,
            "prediction_horizon": pred_horizon,
            "initialization_horizon": init_horizon,
            "normalization": normalization,
            "alignment": alignment,
            "control_affine": control_affine,
        },
        "step_results": [],
    }

    data = np.copy(raw_data)  # never overwrite input

    # -------- Alignment step (drone specific)
    if alignment:
        alignment_settings = controller.alignment_conf
        # Ensure required settings
        alignment_settings["init_horizon"] = init_horizon
        alignment_settings["num_outputs"] = num_outputs
        if verbose:
            print(f"[preprocess_data] Alignment settings: {alignment_settings}")
        input_data = data[:, :num_inputs]
        output_data = data[:, num_inputs:]
        aligned_inputs, aligned_outputs = align_data(
            input_data, output_data, alignment_settings
        )
        data = np.concatenate([aligned_inputs, aligned_outputs], axis=1)

    # -------- Convert to input/output matrices (Hankel block format)
    if control_affine:
        if verbose: print("[preprocess_data] Control affine IO matrices.")
        in_mat, out_mat = make_control_affine_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs
        )
        log["pipeline"].append("control_affine_io_matrix")
        log["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })
    else:
        if verbose: print("[preprocess_data] Standard IO matrices.")
        in_mat, out_mat = make_input_output_matrices(
            data, init_horizon, pred_horizon, num_inputs
        )
        log["pipeline"].append("standard_io_matrix")
        log["step_results"].append({
            "input_matrix_shape": in_mat.shape,
            "output_matrix_shape": out_mat.shape
        })

    # --------- Normalization (optional)
    normalization_stats = None
    if normalization:
        if verbose: print("[preprocess_data] Normalization enabled.")
        if control_affine:
            # For control affine output_dim = num_outputs + num_inputs
            output_dim = num_outputs + num_inputs
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_affine_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        else:
            output_dim = num_outputs
            in_mat, out_mat, in_mean, in_std, out_mean, out_std = normalize_data(
                in_mat, out_mat, init_horizon, num_inputs, output_dim
            )
        normalization_stats = {
            "input_mean": in_mean.tolist(),
            "input_std": in_std.tolist(),
            "output_mean": out_mean.tolist(),
            "output_std": out_std.tolist(),
        }
        log["pipeline"].append("normalization")
        log["step_results"].append({"normalization_stats": normalization_stats})

    # --------- Output result structure
    processed_data = {
        "input_matrix": in_mat,
        "output_matrix": out_mat,
        "normalization_stats": normalization_stats,
        "preprocess_config": log["params"],
        "history": log,
        "preprocess_hash": get_hash(log),
    }

    # -------- Save outputs
    if save_paths is not None:
        if "npy" in save_paths:
            np.save(save_paths["npy"], processed_data)
        if "yaml" in save_paths:
            log_dump = dict(log)
            log_dump.update({"normalization_stats": normalization_stats})
            with open(save_paths["yaml"], "w") as f:
                yaml.safe_dump(log_dump, f)

    return processed_data, log

def find_compatible_processed_data(self):
    """
    Searches for compatible preprocessed data. If a matching preprocessed file
    (preprocess YAML settings identical to current settings) is found,
    loads and returns it; otherwise processes from the best-matching raw data.
    """
    # Get directory and (optionally) a specific run
    data_dir = Path(self.cfg.experiments.data_dir)
    data_run = getattr(self.cfg.experiments, "data_run", None)

    # Compose which preprocess config to use for matching
    wanted_preprocess = dict(getattr(self.cfg.controller, "preprocess", {}))
    if not wanted_preprocess:
        # Use fallback for typical minimal controller settings if preprocess block not present
        for k in ["normalization", "alignment", "control_affine"]:
            wanted_preprocess[k] = getattr(self.cfg.controller, k, False)
        wanted_preprocess["initialization_horizon"] = self.cfg.controller.initialization_horizon
        wanted_preprocess["prediction_horizon"] = self.cfg.controller.prediction_horizon
        wanted_preprocess["num_inputs"] = self.cfg.controller.num_inputs
        wanted_preprocess["num_outputs"] = self.cfg.controller.num_outputs

    # Build candidate data folders
    if data_run:
        candidate_dirs = [data_dir / data_run]
    else:
        candidate_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    best_match = None

    for run_folder in candidate_dirs:
        # Find all matching raw input npy files
        npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
        for cfile in npy_files:
            cfg_file = cfile.parent / "run_config.yaml"
            if not cfg_file.exists():
                continue
            with open(cfg_file) as f:
                rcfg = yaml.safe_load(f)

            # Compare for compatibility
            if (
                rcfg.get('experiment', {}).get('simulation_freq_hz') != self.cfg.experiments.simulation_freq_hz or
                rcfg.get('experiment', {}).get('control_freq_hz') != self.cfg.experiments.control_freq_hz
            ):
                continue

            # Search for ALL matching preprocessed versions
            processed_dir = cfile.parent / "preprocessed"
            matching_preprocessed = []
            if processed_dir.exists():
                yaml_files = sorted(processed_dir.glob("*.yaml"))
                for yfile in yaml_files:
                    npy_file = yfile.with_suffix('.npy')
                    if not npy_file.exists(): continue
                    with open(yfile) as pf:
                        pcfg = yaml.safe_load(pf)
                    actual_preprocess = pcfg.get('preprocessing', {})
                    # Robust deep comparison (allow for missing keys/ordering)
                    keys_to_check = set(wanted_preprocess.keys()).union(set(actual_preprocess.keys()))
                    if all(wanted_preprocess.get(k) == actual_preprocess.get(k) for k in keys_to_check):
                        matching_preprocessed.append((npy_file, pcfg, yfile))

            if matching_preprocessed:
                # Pick the most recent file
                matching_preprocessed.sort(key=lambda tup: tup[0].stat().st_mtime, reverse=True)
                npy_file, pcfg, yfile = matching_preprocessed[0]
                loaded = np.load(npy_file, allow_pickle=True)
                # if produced with np.save(dict(...)) use .item() to unwrap
                if hasattr(loaded, "item"):
                    loaded = loaded.item()
                return loaded, pcfg

            # fallback: best candidate raw if not found
            if best_match is None:
                best_match = cfile

    if best_match:
        # Preprocess & save results for future reuse
        data = np.load(best_match)
        processed, preprocessing_log = preprocess_data(data, self.cfg, verbose=True)
        out_dir = Path(best_match).parent / "preprocessed"
        out_dir.mkdir(exist_ok=True)
        now_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        data_file = out_dir / f"preprocessed_{now_str}.npy"
        yaml_file = out_dir / f"preprocessed_{now_str}.yaml"
        np.save(data_file, processed)
        with open(yaml_file, "w") as f:
            yaml.dump({"preprocessing": wanted_preprocess, "created": now_str}, f)
        return processed, {"preprocessing": wanted_preprocess}

    raise FileNotFoundError(f"No compatible data found in {data_dir}")

def read_data(
    filename: str,
    drone_indexes: Optional[List[int]] = None,
    dtype: Union[str, np.dtype] = np.float64,
    use_cache: bool = True,
    mmap_mode: Optional[str] = "r",
) -> Union[np.ndarray, List[np.ndarray]]:
    """
    Fast CSV reader for drone data with optional .npy caching.

    - filename: path to CSV file (must have a header row).
    - drone_indexes: list of drone indices to return. If None return all rows.
                     If a single-element list, returns a single ndarray (for backward compatibility).
    - dtype: numpy dtype to use (default np.float32). Use np.float64 if you need higher precision.
    - use_cache: if True, save/load a .npy cache next to the csv (same name but .{dtype}.npy).
    - mmap_mode: passed to np.load when loading cached .npy. Use "r" to memory-map the file (zero-copy).
                 Set to None to load into memory.

    Returns:
        If drone_indexes is a single index (or list of length 1), returns np.ndarray for that index's rows.
        Otherwise returns a list of arrays matching drone_indexes order.
    """
    if drone_indexes is None:
        drone_indexes = [0]

    # Build cache filename from csv name and dtype
    try:
        dt = np.dtype(dtype)
        dtype_name = dt.name
    except Exception:
        dtype_name = str(dtype)

    cache_file = None
    if use_cache:
        base, ext = os.path.splitext(filename)
        cache_file = f"{base}.{dtype_name}.npy"

    # If cache exists and is up-to-date, load it (memory-mapped if requested)
    if use_cache and cache_file and os.path.exists(cache_file):
        try:
            csv_mtime = os.path.getmtime(filename)
            cache_mtime = os.path.getmtime(cache_file)
            if cache_mtime >= csv_mtime:
                # cached .npy is newer than CSV -> load
                arr = np.load(cache_file, mmap_mode=mmap_mode)
                # filter requested drone indexes
                results = []
                if drone_indexes is None:
                    rows = arr
                    return rows
                for idx in drone_indexes:
                    sel = arr[arr[:, 1] == idx]
                    results.append(sel.astype(dt, copy=False))
                if len(results) == 1:
                    return results[0]
                return results
        except Exception:
            # any error -> fall back to CSV parsing
            pass

    # No usable cache -> parse CSV with pandas (fast C parser)
    try:
        # Read CSV into DataFrame (let pandas infer columns). This is fast.
        df = pd.read_csv(filename, header=0)
        # Convert everything to numeric where possible; coerce non-numeric to NaN
        df = df.apply(pd.to_numeric, errors="coerce")
        # Drop rows that are entirely NaN (blank lines)
        df = df.dropna(how="all")
        # Optionally, drop rows that contain any NaN (safer: keep rows that are fully numeric)
        df = df.dropna(how="any")
        # Convert to numpy array with requested dtype
        data_matrix = df.to_numpy(dtype=dtype)
    except Exception:
        # Fallback older safe reader (slow) if pandas parsing fails for some reason
        data_rows = []
        with open(filename, "r") as csvfile:
            csvreader = csv.reader(csvfile, delimiter=",")
            header = next(csvreader)  # skip header row
            for row in csvreader:
                if row and any(cell.strip() for cell in row):
                    data_rows.append(row)
        data_matrix = np.array(data_rows, dtype=dtype)

    # Write cache for future fast loads (best-effort, ignore failures)
    if use_cache and cache_file:
        try:
            # use allow_pickle=False for safety; np.save will overwrite existing file
            np.save(cache_file, data_matrix, allow_pickle=False)
        except Exception:
            pass

    # Filter rows by drone_indexes
    results = []
    for idx in drone_indexes:
        sel = data_matrix[data_matrix[:, 1] == idx]
        # ensure dtype matches requested
        if sel.dtype != np.dtype(dtype):
            sel = sel.astype(dtype, copy=False)
        results.append(sel)

    if len(results) == 1:
        return results[0]
    return results


def get_nparray_from_matrix(x):
    return np.array(x).flatten()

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

import os
import numpy as np
import matplotlib.pyplot as plt

def align_data(input_matrix, output_matrix, settings):
    """
    Align data according to settings:
    'type': either 'drone', 'custom', etc.
    Optionally supports 'set_origin' (list), plotting, etc.
    """
    align_type = settings.get("type", "drone")
    if align_type == "drone":
        return align_drone_data(
            input_matrix,
            output_matrix,
            init_horizon=settings.get("init_horizon", 1),
            num_outputs=settings.get("num_outputs", 3),
            set_origin=np.array(settings.get("set_origin", [0,0,1])),
            plot=settings.get("plot", False),
            output_dir=settings.get("output_dir", "outputs"),
        )
    # Add future alignment types here (eg. align_car_data, etc.)
    else:
        raise ValueError(f"Unknown align_type: {align_type}")

def align_drone_data(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    num_outputs: int,
    set_origin = np.array([0,0,1]),
    plot: bool = False,
    output_dir = 'outputs'
):
    """Aligns drone trajectories so that the reference point is at set_origin."""
    # Output-matrix columns: [x1,y1,z1,..., xT,yT,zT]
    for trajidx in range(output_matrix.shape[1]):
        traj = output_matrix[:, trajidx]
        init_pos = traj[(init_horizon-1)*num_outputs : init_horizon*num_outputs]
        dx = init_pos[0] - set_origin[0]
        dy = init_pos[1] - set_origin[1]
        dz = (init_pos[2] - set_origin[2])
        # Translate X, Y, Z
        traj[0::num_outputs] -= dx
        traj[1::num_outputs] -= dy
        traj[2::num_outputs] -= dz
        output_matrix[:, trajidx] = traj
    if plot:
        plot_trajectories(output_matrix, num_outputs, output_dir)
    return input_matrix, output_matrix

def plot_trajectories(matrix, num_outputs, output_dir):
    """matrix: shape (num_outputs*T, N)"""
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Traj {i+1}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Aligned 3D Trajectories")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir,"trajectories_aligned.png")
    plt.savefig(save_path)
    plt.close(fig)