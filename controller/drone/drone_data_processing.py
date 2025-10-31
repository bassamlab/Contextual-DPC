import numpy as np
from matplotlib import pyplot as plt


def align_drone_data(input_matrix, output_matrix, init_horizon, num_outputs):
    #plot_drone_trajectories(output_matrix, num_outputs)
    for trajectory in output_matrix.T:
        # === Step 1: Translate so p[Tini] = [0, 0, 1] ===
        init_pos = trajectory[
            (init_horizon - 1) * num_outputs:(init_horizon) * num_outputs
        ]

        trajectory[0::num_outputs] -= init_pos[0]  # x
        trajectory[1::num_outputs] -= init_pos[1]  # y
        trajectory[2::num_outputs] -= init_pos[2] - 1  # z

    #plot_drone_trajectories(output_matrix, num_outputs)
    return input_matrix, output_matrix


def align_drone_inputs(inputs, u0, y0):

    return inputs


def unalign_drone_inputs(inputs, u0, y0):

    return inputs


def align_drone_outputs(outputs, u0, y0, num_outputs):
    # Extract origin and angle for normalization
    origin = np.zeros(num_outputs)
    origin[0:3] = np.array([y0[0], y0[1], y0[2] - 1])
    # Normalize position data (x, y) with translation and rotation
    outputs -= origin[:, np.newaxis]

    return outputs


def unalign_drone_outputs(outputs, u0, y0, num_outputs):
    # Extract origin and angle for normalization
    origin = np.zeros(num_outputs)
    origin[0:3] = np.array([y0[0], y0[1], y0[2] - 1])

    # Normalize position data (x, y) with translation and rotation
    outputs += origin[:, np.newaxis]

    # Return the normalized trajectory
    return outputs


def plot_drone_trajectories(matrix, num_outputs):
    """
    matrix: shape (3*T, N), each column is [x1,y1,z1,...,xT,yT,zT]
    T: number of time steps
    """
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))  # shape (T, 3)
        x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]
        ax.plot(x, y, z, label=f"Traj {i+1}")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Trajectories")
    # ax.legend()
    plt.tight_layout()
    plt.show()
