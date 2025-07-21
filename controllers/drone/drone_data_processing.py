import numpy as np
from matplotlib import pyplot as plt


def align_drone_output_matrix(output_matrix, init_horizon, num_outputs):
    for trajectory in output_matrix.T:
        # get initial position
        init_pos = trajectory[(init_horizon-1)*num_outputs:(init_horizon)*num_outputs]

        # normalize trajectories such that initial position is [0,0,1]
        trajectory[0::3] -= init_pos[0]
        trajectory[1::3] -= init_pos[1]
        trajectory[2::3] -= init_pos[2]-1

    plot_drone_trajectories(output_matrix)
    return output_matrix

def align_drone_outputs(trajectory, y0):
    # Extract origin and angle for normalization
    origin = np.array([y0[0], y0[1], y0[2]-1])
    print(trajectory)
    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)
    print(positions)
    print(origin[:, None])
    positions -= origin[:, None]  # Translate positions to origin

    return np.array([positions[0], positions[1], positions[2]])

def unalign_drone_outputs(trajectory, y0):


    # Extract origin and angle for normalization
    origin = np.array([y0[0], y0[1], y0[2]-1])

    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)

    positions += origin[:, None]  # Translate positions to origin

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], positions[2]])

def normalize_drone_data(input_matrix, output_matrix, init_horizon, num_inputs, num_outputs):
    input_mean = np.zeros(num_inputs)
    input_std = np.ones(num_inputs)
    output_mean = np.zeros(num_outputs)
    output_std = np.ones(num_outputs)
    for i in range(num_inputs):
        input_mean[i] = np.mean(input_matrix[i::num_inputs, :])
        input_std[i] = np.std(input_matrix[i::num_inputs, :])
        input_matrix[i::num_inputs, :] = (input_matrix[i::num_inputs, :] - input_mean[i])/input_std[i]
    for i in range(num_outputs):
        output_mean[i] = np.mean(output_matrix[i::num_outputs, :])
        output_std[i] = np.std(output_matrix[i::num_outputs, :])
        output_matrix[i::num_outputs, :] = (output_matrix[i::num_outputs, :] - output_mean[i])/output_std[i]

    return input_matrix, output_matrix, input_mean, input_std, output_mean, output_std

def normalize_drone_inputs(inputs, mean, std):
    inputs[0::4] = (inputs[0::4] - mean[0])/std[0]
    inputs[1::4] = (inputs[1::4] - mean[1])/std[1]
    inputs[2::4] = (inputs[2::4] - mean[2])/std[2]
    inputs[3::4] = (inputs[3::4] - mean[3])/std[3]
    return inputs

def normalize_drone_outputs(trajectory, mean, std):
    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)

    positions[0] = (positions[0]-mean[0])/std[0]
    positions[1] = (positions[1]-mean[1])/std[1]
    positions[2] = (positions[2]-mean[2])/std[2]

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], positions[2]])

def denormalize_drone_inputs(inputs, mean, std):
    inputs[0] = (inputs[0]*std[0])+mean[0]
    inputs[1] = (inputs[1]*std[1])+mean[1]
    inputs[2] = (inputs[2]*std[2])+mean[2]
    inputs[3] = (inputs[3]*std[3])+mean[3]
    return inputs

    # Return the normalized trajectory
    return np.array([positions[0], positions[1], positions[2]])

def denormalize_drone_outputs(trajectory, mean, std):
    # Normalize position data (x, y) with translation and rotation
    positions = np.array([trajectory[0], trajectory[1], trajectory[2]])  # shape: (2, n)
    positions[0] = (positions[0]*std[0])+mean[0]
    positions[1] = (positions[1]*std[1])+mean[1]
    positions[2] = (positions[2]*std[2])+mean[2]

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
