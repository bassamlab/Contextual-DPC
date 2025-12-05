import os
import numpy as np
from pathlib import Path

import matplotlib
# Use non-interactive backend for CI / headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pytest
from omegaconf import OmegaConf

from controllers.data_processing.matrix_ops import normalize_data
from controllers.data_processing import plotting

# Safety caps for number of channels/plots to avoid long-running plotting on large inputs.
MAX_INPUT_CHANNELS = 8
MAX_OUTPUT_CHANNELS = 8


def make_synthetic_hankel_like_matrices(
    L=20,  # subtrajectory length (T)
    num_inputs=4,
    num_outputs=3,
    N=12,  # number of subtrajectories (columns)
    input_means=None,
    input_stds=None,
    output_means=None,
    output_stds=None,
):
    if input_means is None:
        input_means = np.linspace(1.0, 5.0, num_inputs)
    if input_stds is None:
        input_stds = np.linspace(2.0, 0.5, num_inputs)
    if output_means is None:
        output_means = np.linspace(-1.0, 2.0, num_outputs)
    if output_stds is None:
        output_stds = np.linspace(1.5, 0.3, num_outputs)

    input_matrix = np.zeros((num_inputs * L, N), dtype=float)
    output_matrix = np.zeros((num_outputs * L, N), dtype=float)

    rng = np.random.RandomState(12345)
    for i in range(num_inputs):
        block = rng.randn(L, N) * input_stds[i] + input_means[i]
        input_matrix[i::num_inputs, :] = block

    for i in range(num_outputs):
        block = rng.randn(L, N) * output_stds[i] + output_means[i]
        output_matrix[i::num_outputs, :] = block

    return input_matrix, output_matrix


def _plot_channel_histograms(matrix, channel_stride, num_channels, out_path_prefix):
    # reduce number of plotted channels if there are many
    plot_channels = min(num_channels, MAX_INPUT_CHANNELS if channel_stride == 4 else MAX_OUTPUT_CHANNELS)
    fig, axs = plt.subplots(1, plot_channels, figsize=(3 * plot_channels, 3), squeeze=False)
    for i in range(plot_channels):
        data = matrix[i::channel_stride, :].ravel()
        axs[0, i].hist(data, bins=40, color="tab:blue", alpha=0.7)
        axs[0, i].set_title(f"ch {i}")
    plt.tight_layout()
    fname = f"{out_path_prefix}.png"
    plt.savefig(fname)
    plt.close(fig)
    return Path(fname)


def test_normalization_changes_distribution_and_generates_plots(tmp_path):
    plot_dir = tmp_path / "norm_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    L = 20
    num_inputs = 4
    num_outputs = 3
    N = 12

    input_matrix_before, output_matrix_before = make_synthetic_hankel_like_matrices(
        L=L,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        N=N,
    )

    inputs_before_hist = _plot_channel_histograms(
        input_matrix_before, channel_stride=num_inputs, num_channels=num_inputs, out_path_prefix=str(plot_dir / "inputs_before_hist")
    )
    outputs_before_hist = _plot_channel_histograms(
        output_matrix_before, channel_stride=num_outputs, num_channels=num_outputs, out_path_prefix=str(plot_dir / "outputs_before_hist")
    )

    plotting.plot_preprocessing_distribution(output_matrix_before, num_outputs, str(plot_dir), fname="endpoints_before.png")
    endpoints_before = plot_dir / "endpoints_before.png"

    assert inputs_before_hist.exists(), "Inputs before histogram not created"
    assert outputs_before_hist.exists(), "Outputs before histogram not created"
    assert endpoints_before.exists(), "Endpoints before distribution plot not created"

    in_mat = input_matrix_before.copy()
    out_mat = output_matrix_before.copy()

    in_mat_norm, out_mat_norm, in_mean, in_std, out_mean, out_std = normalize_data(
        in_mat, out_mat, init_horizon=5, num_inputs=num_inputs, num_outputs=num_outputs
    )

    inputs_after_hist = _plot_channel_histograms(
        in_mat_norm, channel_stride=num_inputs, num_channels=num_inputs, out_path_prefix=str(plot_dir / "inputs_after_hist")
    )
    outputs_after_hist = _plot_channel_histograms(
        out_mat_norm, channel_stride=num_outputs, num_channels=num_outputs, out_path_prefix=str(plot_dir / "outputs_after_hist")
    )

    plotting.plot_preprocessing_distribution(out_mat_norm, num_outputs, str(plot_dir), fname="endpoints_after.png")
    endpoints_after = plot_dir / "endpoints_after.png"

    assert inputs_after_hist.exists(), "Inputs after histogram not created"
    assert outputs_after_hist.exists(), "Outputs after histogram not created"
    assert endpoints_after.exists(), "Endpoints after distribution plot not created"

    # Basic sanity checks for normalization
    assert len(in_mean) == num_inputs
    assert len(in_std) == num_inputs
    assert len(out_mean) == num_outputs
    assert len(out_std) == num_outputs

    tol_mean = 1e-6
    tol_std = 1e-3
    for i in range(num_inputs):
        data = in_mat_norm[i::num_inputs, :].ravel()
        assert abs(np.mean(data)) <= tol_mean, f"Normalized input channel {i} mean not ~0 (was {np.mean(data)})"
        assert abs(np.std(data) - 1.0) <= tol_std, f"Normalized input channel {i} std not ~1 (was {np.std(data)})"

    for i in range(num_outputs):
        data = out_mat_norm[i::num_outputs, :].ravel()
        assert abs(np.mean(data)) <= tol_mean, f"Normalized output channel {i} mean not ~0 (was {np.mean(data)})"
        assert abs(np.std(data) - 1.0) <= tol_std, f"Normalized output channel {i} std not ~1 (was {np.std(data)})"

    print(f"Inputs before histogram:  {inputs_before_hist}")
    print(f"Outputs before histogram: {outputs_before_hist}")
    print(f"Endpoints before plot:    {endpoints_before}")
    print(f"Inputs after histogram:   {inputs_after_hist}")
    print(f"Outputs after histogram:  {outputs_after_hist}")
    print(f"Endpoints after plot:     {endpoints_after}")