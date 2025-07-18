import numpy as np
from matplotlib import pyplot as plt


def normalize_drone_data(data, init_horizon, num_outputs):
    for trajectory in data.T:
        # get initial position
        init_pos = trajectory[(init_horizon-1)*num_outputs:(init_horizon)*num_outputs]

        # normalize trajectories such that initial position is [0,0,1]
        trajectory[0::3] -= init_pos[0]
        trajectory[1::3] -= init_pos[1]
        trajectory[2::3] -= init_pos[2]-1

    plot_drone_trajectories(data)

    return data

def normalize_drone_trajectory(trajectory, y0):
    # Extract origin and angle for normalization
    origin = np.array([y0[0], y0[1], y0[2]-1])

    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)
    positions -= origin[:, None]  # Translate positions to origin

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], positions[2]])

def denormalize_drone_trajectory(trajectory, y0):
    # Extract origin and angle for normalization
    origin = np.array([y0[0], y0[1], y0[2]-1])

    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)
    positions += origin[:, None]  # Translate positions to origin

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], positions[2]])

def plot_drone_trajectories(matrix):
    """
    matrix: shape (3*T, N), each column is [x1,y1,z1,...,xT,yT,zT]
    T: number of time steps
    """
    N = matrix.shape[1]
    T = matrix.shape[0] // 3
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    for i in range(N):
        traj = matrix[:, i].reshape((T, 3))  # shape (T, 3)
        x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]
        ax.plot(x, y, z, label=f"Traj {i+1}")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Trajectories")
    #ax.legend()
    plt.tight_layout()
    plt.show()
