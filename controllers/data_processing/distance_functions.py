import numpy as np
from dtaidistance import dtw

def compute_state_space_distance(trajectory, trajectory_matrix):
    if trajectory.ndim != 1:
        raise ValueError("Trajectory must be 1D.")
    if trajectory_matrix.ndim != 2:
        raise ValueError("Trajectory matrix must be 2D.")
    if trajectory.shape[0] != trajectory_matrix.shape[0]:
        raise ValueError("Shape mismatch.")

    std_dev = np.std(trajectory_matrix, axis=1, ddof=1)
    std_dev[std_dev == 0] = 1
    distances = np.sqrt(
        np.sum(
            ((trajectory_matrix - trajectory[:, np.newaxis]) / (std_dev[:, np.newaxis] + 1e-8)) ** 2,
            axis=0,
        )
    )
    return distances

def calculate_velocity_distance(current_trajectory, training_data_matrix):
    if current_trajectory.ndim != 1:
        raise ValueError("Current trajectory must be 1D.")
    if training_data_matrix.ndim != 2:
        raise ValueError("Training data matrix must be 2D.")
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError("Shape mismatch.")
    distances = np.linalg.norm(
        training_data_matrix[2::5, :] - current_trajectory[2::5, np.newaxis],
        axis=0,
    )
    return distances

def calculate_distance_percentiles(current_trajectory, training_data_matrix):
    if current_trajectory.ndim != 1:
        raise ValueError("Current trajectory must be 1D.")
    if training_data_matrix.ndim != 2:
        raise ValueError("Training data matrix must be 2D.")
    if current_trajectory.shape[0] != training_data_matrix.shape[0]:
        raise ValueError("Shape mismatch.")
    distances = np.linalg.norm(
        training_data_matrix - current_trajectory[:, np.newaxis], axis=0
    )
    return (
        float(np.percentile(distances, 25)),
        float(np.percentile(distances, 50)),
        float(np.percentile(distances, 75)),
    )

def calculate_dtw_distance(current_trajectory, training_data_matrix):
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

def compute_curvature(x, y):
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    curvature = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2) ** (3 / 2)
    curvature[np.isnan(curvature)] = 0
    return curvature

def compute_curvature_distance(current_trajectory, training_data_matrix):
    T = int(current_trajectory.shape[0] / 4)
    current_trajectory = current_trajectory.reshape(T, 4)
    x, y = current_trajectory[:, 0], current_trajectory[:, 1]
    test_curvature = compute_curvature(x, y)
    distances = []
    for i in range(training_data_matrix.shape[1]):
        training_trajectory = training_data_matrix[:, i].reshape(T, 4)
        x_train, y_train = training_trajectory[:, 0], training_trajectory[:, 1]
        training_curvature = compute_curvature(x_train, y_train)
        min_length = min(len(test_curvature), len(training_curvature))
        distance = np.linalg.norm(
            test_curvature[:min_length] - training_curvature[:min_length]
        )
        distances.append(distance)
    distances = np.array(distances)
    return distances

def distance_function_selector(name):
    name = name.lower()
    if name == "euclidean":
        return compute_state_space_distance
    if name == "velocity":
        return calculate_velocity_distance
    if name == "dtw":
        def dtw_wrapper(traj, mat):
            res = []
            for i in range(mat.shape[1]):
                res.append(dtw.distance(traj.reshape(-1, 1), mat[:, i].reshape(-1, 1)))
            return np.array(res)
        return dtw_wrapper
    if name == "curvature":
        return compute_curvature_distance
    raise ValueError(f"Unknown distance function: {name}")