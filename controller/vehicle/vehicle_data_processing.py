import copy

import numpy as np
from matplotlib import pyplot as plt

from controller.vehicle.vehicle_plots import plot_output_matrix


def align_vehicle_data(output_matrix, init_horizon, num_outputs):
    #plot_vehicle_trajectories(output_matrix, num_outputs)

    number_of_trajectories = output_matrix.shape[1]

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:, i]

        reference_x_position = copy.copy(
            trajectory[(init_horizon - 1) * num_outputs + 0]
        )
        reference_y_position = copy.copy(
            trajectory[(init_horizon - 1) * num_outputs + 1]
        )

        for j in range(int(len(trajectory) / num_outputs)):
            # align starting position
            trajectory[j * num_outputs] = (
                trajectory[j * num_outputs] - reference_x_position
            )
            trajectory[j * num_outputs + 1] = (
                trajectory[j * num_outputs + 1] - reference_y_position
            )

    for i in range(number_of_trajectories):
        trajectory = output_matrix[:, i]

        reference_x_position = copy.copy(
            trajectory[(init_horizon - 1) * num_outputs + 0]
        )
        reference_y_position = copy.copy(
            trajectory[(init_horizon - 1) * num_outputs + 1]
        )
        reference_heading_angle = copy.copy(
            trajectory[(init_horizon - 1) * num_outputs + 3]
        )

        for j in range(int(len(trajectory) / num_outputs)):
            # align starting heading angle
            x_position = copy.copy(trajectory[j * num_outputs])
            y_position = copy.copy(trajectory[j * num_outputs + 1])

            trajectory[j * num_outputs] = (
                (x_position - reference_x_position)
                * np.cos(-reference_heading_angle)
                - (y_position - reference_y_position)
                * np.sin(-reference_heading_angle)
                + reference_x_position
            )
            trajectory[j * num_outputs + 1] = (
                (y_position - reference_y_position)
                * np.cos(-reference_heading_angle)
                + (x_position - reference_x_position)
                * np.sin(-reference_heading_angle)
                + reference_y_position
            )
            # normalize heading angle
            new_heading = (
                trajectory[j * num_outputs + 3] - reference_heading_angle
            )
            new_heading = wrap_heading_angle(new_heading)
            trajectory[j * num_outputs + 3] = new_heading

    #plot_vehicle_trajectories(output_matrix, num_outputs)

    return output_matrix


def unalign_vehicle_outputs(trajectory, pose):
    """
    Denormalizes a trajectory based on a given pose by applying translation
    and rotation.

    The function adjusts the input trajectory by aligning its position data
    with the provided
    pose. This involves translating the trajectory by the origin coordinates
    of the pose and
    rotating it by the pose's rotation angle. The trajectory's angles are also
    adjusted
    based on the pose's angle while leaving other trajectory data unchanged.

    Args:
        trajectory: A numpy array representing a trajectory, which consists of
        multiple
            components. It includes position data (x, y), additional data
            (e.g., z), and
            angle data (e.g., yaw, heading).
        pose: A numpy array containing the pose data (x, y, z, yaw), including
        the origin
            (x, y), the z value, and the rotation angle (yaw) to align the
            trajectory.

    Returns:
        numpy.ndarray: The denormalized trajectory, where the position data
        has been
        translated and rotated, and the trajectory angles have been adjusted.
        Other parts
        of the trajectory remain unchanged.
    """
    # Extract origin and angle for normalization
    origin = np.array([pose[0], pose[1]])
    angle = pose[3]

    # Precompute rotation matrix for efficiency
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    rotation_matrix = np.array(
        [[cos_angle, -sin_angle], [sin_angle, cos_angle]]
    )

    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1]])  # shape: (2, n)
    positions = rotation_matrix @ positions  # Apply rotation
    positions += origin[:, None]  # Translate positions to origin

    # Normalize the rest of the trajectory data
    angles = trajectory[3] + angle

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], trajectory[2], angles])


def align_vehicle_outputs(trajectory, pose):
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
    rotation_matrix = np.array(
        [[cos_angle, -sin_angle], [sin_angle, cos_angle]]
    )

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
    trajectory[0] = positions[0]
    trajectory[1] = positions[1]
    trajectory[3] = angles

    # Return the normalized trajectory
    return trajectory


def wrap_heading_angle(angle):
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

def plot_vehicle_trajectories(matrix, num_outputs):
    """
    matrix: shape (3*T, N), each column is [x1,y1,z1,...,xT,yT,zT]
    T: number of time steps
    """
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)

    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))  # shape (T, 3)
        x, y = traj[:, 0], traj[:, 1]
        ax.plot(x, y, label=f"Traj {i+1}")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("2D Trajectories")
    # ax.legend()
    plt.tight_layout()
    plt.show()