from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple, Sequence

import numpy as np
from matplotlib import pyplot as plt


# -------------------------
# Angle helpers
# -------------------------

def wrap_angle_pi(angle: np.ndarray | float) -> np.ndarray | float:
    """
    Wrap angle(s) to [-pi, pi].
    Works for scalars and numpy arrays.
    """
    # Using modulo wrapping avoids repeated if/else and handles large magnitudes robustly
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


# -------------------------
# Alignment for stacked matrices
# -------------------------

def align_vehicle_data(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    init_horizon: int,
    num_inputs: int,
    num_outputs: int,
    plot: bool = False,
    output_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align vehicle trajectories (stacked Hankel-like matrices) so that:
      - position at t = init_horizon-1 is at (0, 0)
      - yaw at t = init_horizon-1 is 0
      - all (x,y) are rotated into that local frame

    Stacked layout assumptions:
      - output_matrix shape: (num_outputs * T, N)
      - channel k over time is output_matrix[k::num_outputs, :]
      - outputs expected (by default): [x, y, v, yaw] -> yaw channel index 3

    Returns:
      (input_matrix, aligned_output_matrix)  (inputs unchanged for now)
    """
    if init_horizon < 1:
        raise ValueError("init_horizon must be >= 1")

    Y = output_matrix.copy()  # don't mutate caller
    N = Y.shape[1]
    T = Y.shape[0] // num_outputs
    if T * num_outputs != Y.shape[0]:
        raise ValueError("output_matrix first dimension must be divisible by num_outputs")

    # Extract channels as (T, N)
    x = Y[0::num_outputs, :]
    y = Y[1::num_outputs, :]
    yaw = Y[3::num_outputs, :] if num_outputs > 3 else None

    t_ref = init_horizon - 1
    if t_ref >= T:
        raise ValueError(f"init_horizon-1={t_ref} exceeds available T={T}")

    # Reference at t_ref per trajectory
    x_ref = x[t_ref, :].copy()
    y_ref = y[t_ref, :].copy()

    if yaw is not None:
        yaw_ref = yaw[t_ref, :].copy()
        # Ensure refs are wrapped before using them
        yaw_ref = wrap_angle_pi(yaw_ref)

        # Translate to origin
        dx = x - x_ref[None, :]
        dy = y - y_ref[None, :]

        # Rotate by -yaw_ref
        c = np.cos(-yaw_ref)[None, :]
        s = np.sin(-yaw_ref)[None, :]
        x_al = c * dx - s * dy
        y_al = s * dx + c * dy

        x[:, :] = x_al
        y[:, :] = y_al
        yaw[:, :] = wrap_angle_pi(yaw - yaw_ref[None, :])
    else:
        # If no yaw channel: only translate
        x[:, :] = x - x_ref[None, :]
        y[:, :] = y - y_ref[None, :]

    if plot:
        _plot_vehicle_trajectories_xy(
            Y, num_outputs=num_outputs,
            output_dir=output_dir,
            title="Aligned vehicle trajectories"
        )

    return input_matrix, Y

def align_vehicle_inputs(inputs, u0, y0):

    return inputs


def unalign_vehicle_inputs(inputs, u0, y0):

    return inputs


def align_vehicle_outputs(
    traj: np.ndarray,
    pose: Sequence[float],
    yaw_index: int = 3,
) -> np.ndarray:
    """
    Align a single trajectory (shape: (num_outputs, T)) to a given pose.

    pose must contain at least x,y and yaw at pose[yaw_index].
    For your default outputs: pose = [x, y, v, yaw].

    Returns a new aligned trajectory.
    """
    traj = np.asarray(traj).copy()
    if traj.ndim != 2:
        raise ValueError("traj must have shape (num_outputs, T)")

    x0, y0 = float(pose[0]), float(pose[1])
    yaw0 = wrap_angle_pi(float(pose[yaw_index]))

    dx = traj[0, :] - x0
    dy = traj[1, :] - y0

    c = np.cos(-yaw0)
    s = np.sin(-yaw0)

    traj[0, :] = c * dx - s * dy
    traj[1, :] = s * dx + c * dy

    if traj.shape[0] > yaw_index:
        traj[yaw_index, :] = wrap_angle_pi(traj[yaw_index, :] - yaw0)

    return traj


def unalign_vehicle_outputs(
    traj: np.ndarray,
    pose: Sequence[float],
    yaw_index: int = 3,
) -> np.ndarray:
    """
    Undo align_vehicle_outputs(): rotate back and translate back.
    traj shape: (num_outputs, T)
    """
    traj = np.asarray(traj).copy()
    if traj.ndim != 2:
        raise ValueError("traj must have shape (num_outputs, T)")

    x0, y0 = float(pose[0]), float(pose[1])
    yaw0 = wrap_angle_pi(float(pose[yaw_index]))

    c = np.cos(yaw0)
    s = np.sin(yaw0)

    x = traj[0, :].copy()
    y = traj[1, :].copy()

    traj[0, :] = c * x - s * y + x0
    traj[1, :] = s * x + c * y + y0

    if traj.shape[0] > yaw_index:
        traj[yaw_index, :] = wrap_angle_pi(traj[yaw_index, :] + yaw0)

    return traj


# -------------------------
# Normalization that also normalizes constraints
# -------------------------

@dataclass
class StandardScalerStacked:
    """
    Standardize stacked matrices of shape (dim*T, N) where channels are interleaved:
      channel k over time = M[k::dim, :]

    Stores mean/std per channel (shape: (dim,))
    """
    mean: np.ndarray  # (dim,)
    std: np.ndarray   # (dim,)

    @staticmethod
    def fit(stacked: np.ndarray, dim: int, eps: float = 1e-9) -> "StandardScalerStacked":
        if stacked.shape[0] % dim != 0:
            raise ValueError("stacked first dimension must be divisible by dim")

        means = np.zeros(dim, dtype=float)
        stds = np.zeros(dim, dtype=float)

        for k in range(dim):
            vals = stacked[k::dim, :].reshape(-1)
            means[k] = float(np.mean(vals))
            stds[k] = float(np.std(vals))
            if stds[k] < eps:
                stds[k] = 1.0  # avoid divide-by-zero; channel is essentially constant

        return StandardScalerStacked(mean=means, std=stds)

    def transform(self, stacked: np.ndarray, dim: int) -> np.ndarray:
        out = stacked.copy()
        for k in range(dim):
            out[k::dim, :] = (out[k::dim, :] - self.mean[k]) / self.std[k]
        return out

    def inverse_transform(self, stacked: np.ndarray, dim: int) -> np.ndarray:
        out = stacked.copy()
        for k in range(dim):
            out[k::dim, :] = out[k::dim, :] * self.std[k] + self.mean[k]
        return out

    def transform_bounds(self, low: np.ndarray, high: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize per-channel bounds (shape: (dim,)).
        """
        low = np.asarray(low, dtype=float).copy()
        high = np.asarray(high, dtype=float).copy()
        if low.shape != self.mean.shape or high.shape != self.mean.shape:
            raise ValueError("bounds must have same shape as mean/std")

        low_n = (low - self.mean) / self.std
        high_n = (high - self.mean) / self.std
        return low_n, high_n


def normalize_vehicle_data_and_constraints(
    input_matrix: np.ndarray,
    output_matrix: np.ndarray,
    num_inputs: int,
    num_outputs: int,
    u_min: np.ndarray,
    u_max: np.ndarray,
    y_min: np.ndarray,
    y_max: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScalerStacked, StandardScalerStacked, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize U/Y stacked matrices AND also normalize the per-channel constraints.

    Returns:
      U_norm, Y_norm,
      u_scaler, y_scaler,
      u_min_norm, u_max_norm,
      y_min_norm, y_max_norm
    """
    u_scaler = StandardScalerStacked.fit(input_matrix, dim=num_inputs)
    y_scaler = StandardScalerStacked.fit(output_matrix, dim=num_outputs)

    U_n = u_scaler.transform(input_matrix, dim=num_inputs)
    Y_n = y_scaler.transform(output_matrix, dim=num_outputs)

    u_min_n, u_max_n = u_scaler.transform_bounds(u_min, u_max)
    y_min_n, y_max_n = y_scaler.transform_bounds(y_min, y_max)

    return U_n, Y_n, u_scaler, y_scaler, u_min_n, u_max_n, y_min_n, y_max_n


# -------------------------
# Plotting (vehicle: 2D XY)
# -------------------------

def _plot_vehicle_trajectories_xy(
    stacked_y: np.ndarray,
    num_outputs: int,
    output_dir: Optional[str] = None,
    title: str = "Vehicle trajectories",
) -> None:
    """
    stacked_y: shape (num_outputs*T, N)
    plots x vs y for each trajectory
    """
    N = stacked_y.shape[1]
    T = stacked_y.shape[0] // num_outputs

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)

    for i in range(N):
        traj = stacked_y[:, i].reshape((T, num_outputs))
        x, y = traj[:, 0], traj[:, 1]
        ax.plot(x, y, linewidth=1.0)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(title)
    ax.axis("equal")
    ax.grid(True, linestyle=":")

    plt.tight_layout()

    if output_dir is None:
        plt.show()
    else:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "vehicle_trajectories_xy.png")
        plt.savefig(path)
        plt.close(fig)