import numpy as np

from controller.vehicle_dpc.vehicle_data_processing import wrap_angle_pi, _plot_vehicle_trajectories_xy


def make_hankel_matrix(trajectory, subtrajectory_length, stride : int = 1):
    """
    Creates a Hankel matrix from a given trajectory and specified subtrajectory length.
    A Hankel matrix is constructed to represent overlapping windows (subtrajectories) of a fixed size,
    extracted from the input trajectory. The subtrajectories are flattened and stored as columns of the matrix.

    Args:
        trajectory (np.ndarray): Array (trajectory_length, number_of_values_per_timestep)
        subtrajectory_length (int): The length of each subtrajectory
        stride (int): The number of timesteps to move the window each step.
    Returns:
        np.ndarray: A 2D array representing the Hankel matrix
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")

    trajectory_length = trajectory.shape[0]
    values_per_timestep = trajectory.shape[1]

    # Last valid start index is trajectory_length - subtrajectory_length
    max_start = trajectory_length - subtrajectory_length
    if max_start < 0:
        raise ValueError(
            "subtrajectory_length is larger than the trajectory length; no windows can be formed."
        )

    number_of_subtrajectories = max_start // stride + 1

    hankel_matrix = np.zeros(
        (subtrajectory_length * values_per_timestep, number_of_subtrajectories),
        dtype=trajectory.dtype,
    )

    for k in range(number_of_subtrajectories):
        start = k * stride
        window = trajectory[start : start + subtrajectory_length, :]
        hankel_matrix[:, k] = window.flatten("C")

    return hankel_matrix

def make_input_output_matrices(
    data_matrix, estimation_horizon, prediction_horizon, number_of_inputs,
    stride: int = 1,
):
    """
    Generates input-output matrices suitable for trajectory-based modeling by converting
    a given data matrix into Hankel matrices.
    """
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]
    subtrajectory_length = estimation_horizon + prediction_horizon

    input_hankel_matrix = make_hankel_matrix(input_matrix, subtrajectory_length, stride=stride)
    output_hankel_matrix = make_hankel_matrix(output_matrix, subtrajectory_length, stride=stride)
    return input_hankel_matrix, output_hankel_matrix

def make_control_affine_input_output_matrices(
    data_matrix, estimation_horizon, prediction_horizon, number_of_inputs,
        stride: int = 1,
):
    """
    Converts absolute input/output data to (Δu, [y, u]) format.

    Returns:
        delta_u: shape (T-1, m)
        extended_output: shape (T-1, p + m)
    """
    input_matrix = data_matrix[:, :number_of_inputs]
    output_matrix = data_matrix[:, number_of_inputs:]

    assert (
        input_matrix.shape[0] == output_matrix.shape[0]
    ), "Mismatched time steps"

    incremental_input_matrix = (input_matrix[1:] - input_matrix[:-1])
    extended_output_matrix = np.hstack([output_matrix[1:], input_matrix[1:]])

    subtrajectory_length = estimation_horizon + prediction_horizon

    incremental_input_hankel_matrix = make_hankel_matrix(
        incremental_input_matrix, subtrajectory_length, stride=stride
    )
    extended_output_hankel_matrix = make_hankel_matrix(
        extended_output_matrix, subtrajectory_length, stride=stride
    )

    return incremental_input_hankel_matrix, extended_output_hankel_matrix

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
    for i in range(num_outputs):
        outputs[i] = (outputs[i] - mean[i]) / (std[i] + 1e-8)
    return outputs

def denormalize_inputs(inputs, mean, std, num_inputs):
    for i in range(num_inputs):
        inputs[i] = (inputs[i] * std[i]) + mean[i]
    return inputs

def denormalize_outputs(outputs, mean, std, num_outputs):
    for i in range(num_outputs):
        outputs[i] = (outputs[i] * std[i]) + mean[i]
    return outputs

# Todo make this the standard align data function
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
    """
    Aligns drone trajectories so that the reference point is at set_origin.
    """
    for trajidx in range(output_matrix.shape[1]):
        traj = output_matrix[:, trajidx]
        init_pos = traj[(init_horizon-1)*num_outputs : init_horizon*num_outputs]
        dx = init_pos[0] - set_origin[0]
        dy = init_pos[1] - set_origin[1]
        dz = (init_pos[2] - set_origin[2])
        traj[0::num_outputs] -= dx
        traj[1::num_outputs] -= dy
        traj[2::num_outputs] -= dz
        output_matrix[:, trajidx] = traj
    if plot:
        from .plotting import plot_drone_trajectories
        plot_drone_trajectories(output_matrix, num_outputs, output_dir)
    return input_matrix, output_matrix

def align_vehicle_data(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    num_outputs: int,
    set_origin: np.ndarray = np.array([0.0, 0.0]),
    set_orientation: float = 0.0,
    plot: bool = False,
    output_dir: str = "outputs",
):
    """
    Align stacked vehicle trajectories (Hankel-like layout) by applying a per-trajectory
    rigid transform (rotation + translation) such that the pose at the end of the
    initialization horizon matches a desired pose.

    After alignment, for each trajectory (column):
      - position at t = init_horizon - 1 is set to `set_origin`  (x0, y0)
      - yaw at t = init_horizon - 1 is set to `set_orientation`
      - all (x, y) samples are rotated/translated accordingly

    Stacked layout assumptions:
      - output_matrix shape: (num_outputs * T, N)
      - channel k over time is output_matrix[k::num_outputs, :]
      - outputs expected (by default): [x, y, v, yaw] -> yaw channel index 3

    Returns:
      (input_matrix, aligned_output_matrix)  (inputs unchanged)
    """
    if init_horizon < 1:
        raise ValueError("init_horizon must be >= 1")

    aligned_output_matrix = output_matrix.copy()  # don't mutate caller

    num_trajectories = aligned_output_matrix.shape[1]
    time_steps = aligned_output_matrix.shape[0] // num_outputs
    if time_steps * num_outputs != aligned_output_matrix.shape[0]:
        raise ValueError("output_matrix first dimension must be divisible by num_outputs")

    # Extract channels as (T, N)
    x_channel = aligned_output_matrix[0::num_outputs, :]
    y_channel = aligned_output_matrix[1::num_outputs, :]
    yaw_channel = aligned_output_matrix[3::num_outputs, :] if num_outputs > 3 else None

    t_ref = init_horizon - 1
    if t_ref >= time_steps:
        raise ValueError(f"init_horizon-1={t_ref} exceeds available T={time_steps}")

    # Reference pose (per trajectory) at t_ref
    x_ref = x_channel[t_ref, :].copy()  # shape (N,)
    y_ref = y_channel[t_ref, :].copy()  # shape (N,)

    # Desired target pose
    target_x = float(set_origin[0])
    target_y = float(set_origin[1])
    target_yaw = wrap_angle_pi(float(set_orientation))

    # Translate points so ref position becomes origin in a local frame
    dx = x_channel - x_ref[None, :]
    dy = y_channel - y_ref[None, :]

    if yaw_channel is not None:
        yaw_ref = wrap_angle_pi(yaw_channel[t_ref, :].copy())  # shape (N,)

        # Rotation that maps yaw_ref -> target_yaw:
        # yaw' = yaw - yaw_ref + target_yaw
        rotation_angle = wrap_angle_pi(target_yaw - yaw_ref)  # shape (N,)

        c = np.cos(rotation_angle)[None, :]
        s = np.sin(rotation_angle)[None, :]

        # Rotate translated positions and then shift to target origin
        x_aligned = c * dx - s * dy + target_x
        y_aligned = s * dx + c * dy + target_y

        x_channel[:, :] = x_aligned
        y_channel[:, :] = y_aligned
        yaw_channel[:, :] = wrap_angle_pi(yaw_channel - yaw_ref[None, :] + target_yaw)

    else:
        # Without yaw we can only translate position (no orientation alignment possible)
        x_channel[:, :] = dx + target_x
        y_channel[:, :] = dy + target_y

    if plot:
        _plot_vehicle_trajectories_xy(
            aligned_output_matrix,
            num_outputs=num_outputs,
            output_dir=output_dir,
            title="Aligned vehicle trajectories",
        )

    return input_matrix, aligned_output_matrix

def get_nparray_from_matrix(x):
    return np.array(x).flatten()
