import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def plot_output_matrix(
    output_matrix, num_outputs, ax=None, color=(0.3, 0.3, 0.3, 0.5), linewidth=1.0
):
    """
    Plots 2D trajectories from the output_matrix.

    Parameters:
    - output_matrix: np.ndarray of shape (num_outputs * time_steps, num_trajectories)
    - num_outputs: int, number of outputs per time step (e.g., 4 if you have [x, y, v, theta])
    - ax: Optional matplotlib Axes object. If None, a new figure and axes are created.
    - color: RGBA tuple or list of colors per trajectory (optional)
    - linewidth: float, width of the plotted lines
    """
    if output_matrix.shape[1] == 0:
        print("Empty matrix: nothing to plot.")
        return ax

    # Create new figure/axes if not provided
    if ax is None:
        fig, ax = plt.subplots()

    lines = []

    for i in range(output_matrix.shape[1]):
        traj = output_matrix[:, i]
        x = traj[0::num_outputs]
        y = traj[1::num_outputs]
        ax.plot(x, y, color=color, linewidth=linewidth)

    # Plot using LineCollection for efficiency
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Trajectory Plot")

    plt.show()

    return ax
