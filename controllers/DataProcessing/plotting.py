import os
import numpy as np
import matplotlib.pyplot as plt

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
    save_path = os.path.join(output_dir, "trajectories_aligned.png")
    plt.savefig(save_path)
    plt.close(fig)


def plot_preprocessing_distribution(matrix, num_outputs, output_dir):
    """
    Plot distribution of trajectory endpoints and save to output_dir.
    """
    T = matrix.shape[0] // num_outputs
    N = matrix.shape[1]
    endpoints = []
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        endpoints.append(traj[-1, :2])  # 2D histogram: XY endpoint
    endpoints = np.array(endpoints)
    plt.figure(figsize=(7, 6))
    plt.hist2d(endpoints[:, 0], endpoints[:, 1], bins=40, cmap="Blues")
    plt.xlabel("Endpoint X")
    plt.ylabel("Endpoint Y")
    plt.title("Distribution of Trajectory Endpoints (XY)")
    plt.colorbar(label="Count")
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "endpoint_distribution.png"))
    plt.close()


def plot_output_matrix(output_matrix):
    """
    Plot trajectories in output_matrix as 2D xy curves.
    """
    step = 4  # Default for 3D coords: x, y, z, skip
    for idx in range(output_matrix.shape[1]):
        plt.plot(
            output_matrix[0:5*step:step, idx],
            output_matrix[1:5*step+1:step, idx],
            color="tab:green",
            linewidth=0.8,
            label=("Training Trajectory" if idx == 0 else None),
        )
        plt.plot(
            output_matrix[5*step::step, idx],
            output_matrix[5*step+1::step, idx],
            color="tab:purple",
            linewidth=0.8,
        )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Selected Output Matrix Trajectories")
    plt.show()

def plot_xyz_trajectories(matrix, num_outputs, output_dir, fname):
    """
    Plots only the XYZ coordinates of each trajectory.
    """
    N = matrix.shape[1]
    T = matrix.shape[0] // num_outputs
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(N):
        traj = matrix[:, i].reshape((T, num_outputs))
        if num_outputs < 3:
            continue  # Not enough dims for XYZ
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=f"Traj {i + 1}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(fname.replace("_", " ").title())
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, fname)
    if not os.path.exists(save_path):
        plt.savefig(save_path)
    plt.close(fig)


def plot_distance_histogram(metadata, output_dir, fname="distance_histogram.png"):
    import matplotlib.pyplot as plt
    if "dvals" in metadata and metadata["dvals"] is not None:
        plt.figure(figsize=(6,4))
        plt.hist(metadata["dvals"], bins=40, color="tab:blue", alpha=0.7)
        plt.xlabel("Pairwise Distance")
        plt.ylabel("Count")
        plt.title("Pairwise Distance Histogram")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, fname))
        plt.close()