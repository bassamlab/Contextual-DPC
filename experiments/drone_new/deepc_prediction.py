from copy import deepcopy
import os
from math import floor
from typing import Optional, Dict, Any

import numpy as np
import json
import matplotlib.pyplot as plt
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig

# Project imports - these must be importable from your project root
from controllers.drone.drone_dpc import DroneDPC
from controllers.data_processing import read_data, make_input_output_matrices, make_control_affine_input_output_matrices


# --------------------------
# Helpers: simple data loading (mirrors BaseDroneExperiment)
# --------------------------
def _find_latest_inputs_outputs_file(data_dir: str = "data/drone") -> Optional[str]:
    """
    Simple helper that mimics the logic in BaseDroneExperiment.setup_data_and_planner:
    - looks for files starting with 'inputs_outputs' and ending with '.csv' in data_dir
    - extracts the numeric part and returns the path to the file with the largest number
    Returns None if directory missing or no match found.
    """
    if not data_dir or not os.path.isdir(data_dir):
        return None
    files = [
        f for f in os.listdir(data_dir)
        if f.startswith("inputs_outputs") and f.endswith(".csv")]
    if not files:
        return None
    numbers = []
    for f in files:
        digits = ''.join(filter(str.isdigit, f))
        try:
            numbers.append(int(digits))
        except Exception:
            # skip files without a clear numeric suffix
            continue
    if not numbers:
        return None
    latest_idx = max(numbers)
    latest_name = f"inputs_outputs{latest_idx}.csv"
    return os.path.join(data_dir, latest_name)


# --------------------------
# Plotting utilities
# --------------------------
def set_axes_equal(ax):
    """Set equal scaling for 3D plots in matplotlib."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)
    max_range = max(x_range, y_range, z_range)
    ax.set_xlim3d([x_middle - max_range / 2, x_middle + max_range / 2])
    ax.set_ylim3d([y_middle - max_range / 2, y_middle + max_range / 2])
    ax.set_zlim3d([z_middle - max_range / 2, z_middle + max_range / 2])


def plot_prediction_example(preds, trues, init_outputs=None, label_suffix="", show_3d=True):
    """
    preds, trues: arrays shape (num_outputs, horizon)
    init_outputs: optional initial outputs (num_outputs, init_h) to show continuity
    """
    num_outputs, T = preds.shape
    t = np.arange(T)

    # per-axis subplots (up to 3)
    cols = min(num_outputs, 3)
    plt.figure(figsize=(4 * cols, 3))
    for k in range(cols):
        ax = plt.subplot(1, cols, k + 1)
        ax.plot(t, preds[k, :], 'b--o', label='pred')
        ax.plot(t, trues[k, :], 'r-', label='true')
        ax.set_xlabel('horizon step')
        ax.set_title(f'Output {k} {label_suffix}')
        ax.grid(True)
        ax.legend()
    plt.tight_layout()

    # 3D trajectory if at least 3 outputs
    if show_3d and num_outputs >= 3:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(preds[0, :], preds[1, :], preds[2, :], 'b--o', label='pred')
        ax.plot(trues[0, :], trues[1, :], trues[2, :], 'r-', label='true')
        if init_outputs is not None and init_outputs.shape[1] > 0:
            # show last initial point
            last_init = init_outputs[:, -1]
            ax.scatter(last_init[0], last_init[1], last_init[2], c='g', marker='x', s=50, label='init last')
        set_axes_equal(ax)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"3D prediction vs true {label_suffix}")
        ax.legend()
        plt.tight_layout()
    #plt.show()


# --------------------------
# Core evaluation routine
# --------------------------
def run_deepc_prediction(
    data: np.ndarray,
    cfg: DictConfig,
    out_dir: str,
    train_frac: float = 0.6,
    sample_step: int = 5,
    visualize: bool = True,
    max_plot_examples: int = 3,
    max_test_points: int = 500,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """
    Core routine that performs the training/test split, constructs DroneDPC,
    runs sliding-window predictions, saves matrices/predictions, and returns metrics.
    """
    os.makedirs(out_dir, exist_ok=True)

    ctrl = cfg.controller
    init_h = int(ctrl.initialization_horizon)
    pred_h = int(ctrl.prediction_horizon)
    num_inputs = int(ctrl.num_inputs)
    num_outputs = int(ctrl.num_outputs)
    control_affine = bool(getattr(ctrl, "control_affine", False))

    # Trim possible leading time/drone-index columns
    if data.shape[1] > (num_inputs + num_outputs):
        data = data[:, 2:]# first two are time and drone idx like in your experiment pipeline

    #splitting data
    N = data.shape[0] #check length of the path
    train_len = int(floor(N * train_frac))
    if N - train_len < (init_h + pred_h):
        raise ValueError("Not enough test data after splitting: reduce train_frac or add more data")

    test_len = min(N-train_len-init_h, max_test_points) #setting an upper bound to the data in the test set
    train_raw = data[:train_len, :]
    test_raw = data[train_len:train_len+test_len, :]  # include overlap so we can build the first initial window

    # Setup planner
    planner = DroneDPC(train_raw, cfg)

    # Save training matrices (these are the processed matrices used by the planner)
    training_input_matrix = planner.full_input_matrix
    training_output_matrix = planner.full_output_matrix
    np.save(os.path.join(out_dir, "training_input_matrix.npy"), training_input_matrix)
    np.save(os.path.join(out_dir, "training_output_matrix.npy"), training_output_matrix)

    # If normalization was enabled inside planner, save normalization stats
    if getattr(ctrl, "normalization", False):
        try:
            np.savez(
                os.path.join(out_dir, "normalization_stats.npz"),
                input_mean=planner.input_mean,
                input_std=planner.input_std,
                output_mean=planner.output_mean,
                output_std=planner.output_std,
            )
        except Exception:
            # ignore if attributes not present
            pass

    # Build test matrices using the project's helper so shapes match expected DPC format.
    # If control-affine, use affine version to match planner expectations.
    if control_affine:
        test_input_matrix, test_output_matrix = (
            make_control_affine_input_output_matrices(test_raw,init_h,pred_h,num_inputs,))
    else:
        test_input_matrix, test_output_matrix = make_input_output_matrices(test_raw,init_h,pred_h,num_inputs)

    np.save(os.path.join(out_dir, "test_input_matrix.npy"), test_input_matrix)
    np.save(os.path.join(out_dir, "test_output_matrix.npy"), test_output_matrix)

    # Slide through test_raw contiguous windows and generate predictions
    test_start_row = init_h  # relative to test_raw (we included overlap)
    test_end_row = test_raw.shape[0] - pred_h + 1

    predicted_list = []
    measured_list = []
    init_inputs_list = []
    init_outputs_list = []
    indices = []
    examples_for_plot = []

    print(test_start_row, test_end_row, sample_step)
    for t_rel in range(test_start_row, test_end_row, sample_step):
        init_window = test_raw[t_rel - init_h:t_rel, :]  # shape (init_h, features)
        future_window = test_raw[t_rel:t_rel + pred_h, :]  # shape (pred_h, features)

        # Build initial inputs & outputs (raw)
        initial_inputs = init_window[:, :num_inputs].T.copy()  # (num_inputs, init_h)
        initial_outputs_raw = init_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, init_h)

        # For control-affine planners, DroneDPC expects initial_outputs to include inputs
        # appended to outputs (output_dim = num_outputs + num_inputs). Stack them.
        if control_affine:
            # Ensure shapes match: both have second axis init_h
            if initial_inputs.shape[1] != initial_outputs_raw.shape[1]:
                raise RuntimeError("Initialization horizon mismatch between inputs and outputs")
            initial_outputs = np.vstack([initial_outputs_raw, initial_inputs])  # (num_outputs+num_inputs, init_h)
        else:
            initial_outputs = initial_outputs_raw  # (num_outputs, init_h)

        # reference trajectory: only state outputs are provided (num_outputs x pred_h)
        # DroneDPC.pad_reference_trajectory will pad rows to planner.output_dim if needed.
        reference_traj = future_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, pred_h)

        try:
            roll, pitch, yaw, thrust, x_pred, y_pred, z_pred = planner.plan(
                initial_inputs=initial_inputs,
                initial_outputs=initial_outputs,
                reference_trajectory=reference_traj,
            )
        except Exception as e:
            # skip failures but log the index and the exception
            print(f"planner.plan() failed at test index {t_rel} with exception: {e}")
            continue

        # Assemble predicted output matrix (num_outputs, pred_h).
        # Planner returns x,y,z as arrays; for control_affine these are still position rows.
        preds = np.vstack([x_pred, y_pred, z_pred])[:num_outputs, :]
        trues = future_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, pred_h)

        predicted_list.append(preds)
        measured_list.append(trues)
        init_inputs_list.append(initial_inputs)
        init_outputs_list.append(initial_outputs)
        # map to original-data row index of prediction start
        indices.append(t_rel + (train_len - init_h))

        if visualize and len(examples_for_plot) < max_plot_examples:
            examples_for_plot.append((deepcopy(preds), deepcopy(trues), deepcopy(initial_outputs), indices[-1]))

    if not predicted_list:
        raise RuntimeError("No predictions were generated from the test data windows.")


    predicted_arr = np.stack(predicted_list, axis=0)  # (num_examples, num_outputs, pred_h)
    measured_arr = np.stack(measured_list, axis=0)
    init_inputs_arr = np.stack(init_inputs_list, axis=0)
    init_outputs_arr = np.stack(init_outputs_list, axis=0)
    indices_arr = np.array(indices, dtype=int)

    # Save predictions
    predictions_file = os.path.join(out_dir, "predictions.npz")
    np.savez(
        predictions_file,
        indices=indices_arr,
        predicted_outputs=predicted_arr,
        measured_outputs=measured_arr,
        initial_inputs=init_inputs_arr,
        initial_outputs=init_outputs_arr,
    )

    # Compute metrics
    err = predicted_arr - measured_arr  # shape (num_examples, num_outputs, pred_h)
    mse_per_axis = np.mean(err ** 2, axis=(0, 2))  # per-output averaged across examples and horizon
    rmse_per_axis = np.sqrt(mse_per_axis)
    mae_per_axis = np.mean(np.abs(err), axis=(0, 2))
    overall_rmse = np.sqrt(np.mean(err ** 2))
    overall_mae = np.mean(np.abs(err))

    metrics = {
        "rmse_per_axis": rmse_per_axis.tolist(),
        "mae_per_axis": mae_per_axis.tolist(),
        "overall_rmse": float(overall_rmse),
        "overall_mae": float(overall_mae),
        "num_examples": int(predicted_arr.shape[0]),
    }

    # Save metrics to JSON
    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)

    # Visualize and save example predictions if requested
    saved_example_paths: List[str] = []
    if visualize or save_plots and examples_for_plot:
        for i, (preds, trues, init_outs, abs_idx) in enumerate(examples_for_plot):
            label_suffix = f"(start_row {abs_idx})"
            save_prefix = None
            if save_plots:
                save_prefix = os.path.join(out_dir, f"prediction_example_{i}_startrow_{abs_idx}")
            saved = plot_prediction_example(
                preds,
                trues,
                init_outputs=init_outs,
                label_suffix=label_suffix,
                save_prefix=save_prefix,
                show_3d=True,
                show_plot=visualize and not save_plots  # show only if user wants display and not saving
            )
            saved_example_paths.extend(saved)

    saved_files = {
        "training_input_matrix": training_input_path,
        "training_output_matrix": training_output_path,
        "test_input_matrix": test_input_path,
        "test_output_matrix": test_output_path,
        "predictions": predictions_file,
        "metrics": metrics_path,
        "normalization_stats": normalization_stats_path,
        "example_plots": saved_example_paths,
    }

    return {
        "rmse_per_axis": rmse_per_axis,
        "mae_per_axis": mae_per_axis,
        "overall_rmse": overall_rmse,
        "overall_mae": overall_mae,
        "num_examples": predicted_arr.shape[0],
        "saved_files": saved_files,
    }


# --------------------------
# Hydra-friendly top-level entrypoint (uses simple data loading)
# --------------------------
def DeePCprediction(cfg: DictConfig,
                    out_dir_override: Optional[str] = None,
                    train_frac: Optional[float] = None,
                    sample_step: Optional[int] = None,
                    visualize: bool = True,
                    max_plot_examples: int = 3) -> Dict[str, Any]:
    """
    Hydra-friendly entrypoint.

    Uses the simple data-loading logic from BaseDroneExperiment:
      - looks for the latest file in cfg.data_dir if present, else data/drone
      - reads it with read_data and removes first two columns (time, drone idx)

    Args:
        cfg: Hydra/OmegaConf DictConfig (dot-accessible)
        out_dir_override: optional override for output dir
        train_frac, sample_step, visualize, max_plot_examples: same as run_deepc_prediction

    Returns:
        dict with metrics and saved file paths (same structure as run_deepc_prediction).
    """
    # Accept plain dicts too
    if not isinstance(cfg, DictConfig):
        cfg = OmegaConf.create(cfg)

    # Determine data directory (prefer cfg.experiments.data_dir or cfg.data_dir if present)
    data_dir = None
    if hasattr(cfg, "experiments") and isinstance(cfg.experiments, DictConfig):
        data_dir = getattr(cfg.experiments, "data_dir", None)
    if data_dir is None:
        data_dir = getattr(cfg, "data_dir", None)

    # default fallback to "data/drone" if cfg doesn't specify
    data_dir = data_dir or "data/drone"
    latest = _find_latest_inputs_outputs_file(data_dir)
    if latest is None:
        raise FileNotFoundError(f"No inputs_outputs*.csv files found in {data_dir}")

    # Load using project's read_data and drop first two columns to match BaseDroneExperiment
    data = read_data(latest)
    if data.shape[1] > 2:
        data = data[:, 2:]
    else:
        # If file doesn't have extra cols, keep as-is
        data = data

    out_dir = HydraConfig.get().run.dir #retreiving hydra output directory
    train_frac = train_frac if (train_frac is not None) else 0.6
    sample_step = sample_step if (sample_step is not None) else 1

    results = run_deepc_prediction(
        data=data,
        cfg=cfg,
        out_dir=out_dir,
        train_frac=train_frac,
        sample_step=sample_step,
        visualize=visualize,
        max_plot_examples=max_plot_examples,
    )
    return results