import os
import numpy as np
from pathlib import Path

import matplotlib
# Use non-interactive backend for CI / headless environments
matplotlib.use("Agg")

import pytest

from controllers.data_processing.matrix_ops import align_drone_data
from controllers.data_processing import plotting


def make_dummy_trajectories(T=5, num_outputs=3, N=2, offsets=None):
    """
    Create an output_matrix with shape (T * num_outputs, N).
    Each trajectory's initial position (t=0) will be set to the corresponding offset.
    Trajectories then move linearly so we can see a curve in the plots.
    """
    if offsets is None:
        offsets = [np.array([1.0, 2.0, 3.0]) + i for i in range(N)]

    out = np.zeros((T * num_outputs, N), dtype=float)
    for j in range(N):
        init = offsets[j]
        # simple linear motion for demonstration
        for t in range(T):
            pos = init + 0.1 * t * np.array([1.0, -0.5, 0.2])
            out[t * num_outputs + 0, j] = pos[0]
            out[t * num_outputs + 1, j] = pos[1]
            out[t * num_outputs + 2, j] = pos[2]
    return out


def test_align_drone_data_with_plots(tmp_path):
    """
    Verify align_drone_data recenters trajectories so the initial position equals set_origin,
    and produce plots before/after alignment to visually confirm the operation.

    The test checks:
      - plots (before and after) are created in tmp_path / "plots"
      - after alignment the initial position of every trajectory equals set_origin (within tolerance)
    """
    plot_dir = tmp_path / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    T = 6
    num_outputs = 3
    N = 3

    # Create three trajectories with different initial offsets
    offsets = [np.array([2.0, -1.0, 1.5]), np.array([-0.5, 0.7, 2.0]), np.array([1.2, 1.2, 0.2])]
    out_mat = make_dummy_trajectories(T=T, num_outputs=num_outputs, N=N, offsets=offsets)
    in_mat = np.zeros(( (T) * 4, N))  # dummy input matrix (unused by alignment)

    # Save a copy of the original matrix for plotting
    out_before = out_mat.copy()

    # Plot before alignment (visual proof)
    plotting.plot_trajectories(out_before, num_outputs, str(plot_dir), fname="trajectories_before.png")

    # Choose a set_origin different from current initials to demonstrate translation
    set_origin = np.array([0.0, 0.0, 1.0])
    init_horizon = 1

    # Run alignment; this modifies out_mat in-place and will also generate a plot due to plot=True
    aligned_in, aligned_out = align_drone_data(
        in_mat,
        out_mat,
        init_horizon,
        num_outputs,
        set_origin=set_origin,
        plot=True,
        output_dir=str(plot_dir),
    )

    # Plotting produced 'trajectories_aligned.png' in the plot_dir. Also we previously saved trajectories_before.png.
    before_path = plot_dir / "trajectories_before.png"
    aligned_path = plot_dir / "trajectories_aligned.png"

    assert before_path.exists(), f"Before-alignment plot not found at {before_path}"
    assert aligned_path.exists(), f"After-alignment plot not found at {aligned_path}"

    # Verify initial positions (at time index init_horizon-1) of every trajectory equal set_origin (within tolerance)
    tol = 1e-8
    for j in range(N):
        traj = aligned_out[:, j].reshape((T, num_outputs))
        init_pos = traj[init_horizon - 1, :3]
        assert np.allclose(init_pos, set_origin, atol=tol), f"Trajectory {j} init pos {init_pos} != {set_origin}"

    # Optionally, make the plots available for manual inspection by returning the paths (not required by pytest)
    # Print paths so test logs include where the visualizations are saved
    print(f"Saved before-alignment visualization to: {before_path}")
    print(f"Saved after-alignment visualization to:  {aligned_path}")