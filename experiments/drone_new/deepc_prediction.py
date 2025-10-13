import os
from copy import deepcopy
from math import floor

import numpy as np
from matplotlib import pyplot as plt

from controllers.base.dpc import dpc_data
from controllers.base.dpc_predictor import DPCPredictor, DPCConfig
from controllers.data_processing import contextual_sampling, random_sampling, make_input_output_matrices, read_data, \
    normalize_data, normalize_inputs, normalize_outputs, denormalize_outputs
from controllers.drone.configs import drone_dpc_config
from controllers.drone.drone_data_processing import align_drone_outputs, align_drone_data, \
    unalign_drone_outputs

TRAINING_FRAC = 0.6

def DeePCprediction(cfg):
    """" I need to put a better description here.
    """
    ctrl = cfg.controller #shorter name for controller settings
    #loading data
    if cfg.verbose: print("[DEBUG] Setting up data")
    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                     if f.startswith('inputs_outputs') and f.endswith('.csv')]
    latest_data_file = f'data/drone/inputs_outputs{max(numbers_filenames)}.csv'
    data_matrix = read_data(latest_data_file)
    if cfg.verbose: print(f"[DEBUG] Latest data file: {latest_data_file}")
    #data_matrix = read_data(f'data/drone/inputs_outputs12.csv')

    training_size = floor(TRAINING_FRAC * len(data_matrix))



    #splitting data in training and test data
    training_input_matrix, training_output_matrix = make_input_output_matrices(data_matrix[:training_size, :],
                                                                               ctrl.initialization_horizon,
                                                                               ctrl.prediction_horizon, number_of_inputs=ctrl.num_inputs)
    test_input_matrix, test_output_matrix = make_input_output_matrices(data_matrix[training_size:, :],
                                                                               ctrl.initialization_horizon,
                                                                               ctrl.prediction_horizon, number_of_inputs=ctrl.num_inputs)


    #applying options onto training data
    # DeePC Normalize initial positions to always be [0, 0]
    #if ctrl.alignment:
    #    _, training_output_matrix = align_drone_data(0, training_output_matrix ,ctrl.initialization_horizon, ctrl.num_outputs)
    if ctrl.normalization:
        training_input_matrix, training_output_matrix, input_mean, input_std, output_mean, output_std = normalize_data(training_input_matrix, training_output_matrix, ctrl.initialization_horizon, ctrl.num_inputs, ctrl.num_outputs)


    data = dpc_data(training_input_matrix, training_output_matrix)

    config = DPCConfig()
    config.NUM_TRAJECTORIES = ctrl.num_trajectories
    config.NUM_TRAJ = ctrl.num_traj
    config.LAMBDA_G = ctrl.lambda_g
    config.LAMBDA_SIGMA = ctrl.lambda_sigma
    config.NUM_OUTPUTS = ctrl.num_outputs
    config.NUM_INPUTS = ctrl.num_inputs
    config.PREDICTION_HORIZON = ctrl.prediction_horizon
    config.INITIALIZATION_HORIZON = ctrl.initialization_horizon
    config.DTK = ctrl.dtk
    predictor = DPCPredictor(data, config)

    # shuffled_indices = np.random.permutation(test_output_matrix.shape[1])
    # shuffled_indices = np.arange(test_output_matrix.shape[1])
    shuffled_indices = np.arange(100)

    for i in shuffled_indices:
        initial_inputs = test_input_matrix[:ctrl.num_inputs*ctrl.initialization_horizon, i]
        initial_outputs = test_output_matrix[:ctrl.num_outputs*ctrl.initialization_horizon, i]
        future_inputs = test_input_matrix[ctrl.num_inputs*ctrl.initialization_horizon:, i]
        measured_outputs = test_output_matrix[ctrl.num_outputs * ctrl.initialization_horizon:, i]

        normalized_initial_inputs = deepcopy(initial_inputs)
        normalized_initial_outputs = deepcopy(initial_outputs)
        normalized_initial_outputs = normalized_initial_outputs.reshape(ctrl.num_outputs,
                                                                        ctrl.initialization_horizon, order='F')
        normalized_future_inputs = deepcopy(future_inputs)

        if ctrl.alignment:
            x0 = initial_outputs[-3:]
            normalized_initial_outputs = align_drone_outputs(normalized_initial_outputs, 0, x0, ctrl.num_outputs)
        if ctrl.normalization:
            normalized_initial_inputs = normalize_inputs(normalized_initial_inputs, input_mean, input_std, ctrl.num_inputs)
            normalized_initial_outputs = normalize_outputs(normalized_initial_outputs, output_mean, output_std, ctrl.num_outputs)

            normalized_future_inputs = normalize_inputs(normalized_future_inputs, input_mean, input_std, ctrl.num_inputs)


        if ctrl.sampling == "contextual":
            selected_indices = contextual_sampling(training_output_matrix[:ctrl.initialization_horizon*ctrl.num_outputs], normalized_initial_outputs.T.ravel(),normalized_initial_outputs.T.ravel(), initial_outputs,ctrl.num_traj)
            data.input_matrix = training_input_matrix[:, selected_indices]
            data.output_matrix = training_output_matrix[:, selected_indices]
        else:
            data.input_matrix = training_input_matrix
            data.output_matrix = training_output_matrix

        predicted_outputs, g = predictor.predict_outputs(normalized_initial_inputs, normalized_initial_outputs, normalized_future_inputs)

        if ctrl.normalization:
            predicted_outputs = denormalize_outputs(predicted_outputs, output_mean, output_std)
        if ctrl.alignment:
            predicted_outputs = unalign_drone_outputs(predicted_outputs, x0)

        error = np.linalg.norm(measured_outputs.reshape(ctrl.num_outputs, ctrl.prediction_horizon, order='F') - predicted_outputs)

        plot_trajectories(initial_outputs, measured_outputs, predicted_outputs, ctrl.prediction_horizon, label_suffix=f" (Iteration {i})")

    print(error)


def plot_trajectories(initial_outputs, measured_outputs, predicted_outputs, horizon, label_suffix=""):
    """
    Plot 2D XY trajectories of initial, measured, and predicted data.

    Parameters:
    - initial_outputs: flat array with format [x1, y1, v1, yaw1, ..., xT, yT, vT, yawT]
    - measured_outputs: flat array with same format as above
    - predicted_outputs: 2D array of shape (4, N), where rows are [x, y, v, yaw]
    - horizon: number of time steps in the initial_outputs
    - label_suffix: optional string to add to plot labels for clarity
    """
    # Extract x and y from initial_outputs
    initial_outputs = np.array(initial_outputs)
    measured_outputs = np.array(measured_outputs)
    predicted_outputs = np.array(predicted_outputs)

    x_init = initial_outputs[0::3][:horizon]
    y_init = initial_outputs[1::3][:horizon]
    z_init = initial_outputs[2::3][:horizon]

    x_meas = measured_outputs[0::3]
    y_meas = measured_outputs[1::3]
    z_meas = measured_outputs[2::3]

    x_pred = predicted_outputs[0]
    y_pred = predicted_outputs[1]
    z_pred = predicted_outputs[2]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(x_init, y_init, z_init, 'bo-', label=f"Initial Trajectory{label_suffix}")
    ax.plot(x_meas, y_meas, z_meas, 'gx-', label=f"Measured Trajectory{label_suffix}")
    ax.plot(x_pred, y_pred, z_pred, 'r.--', label=f"Predicted Trajectory{label_suffix}")

    set_axes_equal(ax)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("3D Trajectory Comparison")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()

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

