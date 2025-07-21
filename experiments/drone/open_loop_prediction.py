import os
from copy import deepcopy
from math import floor

import numpy as np
from matplotlib import pyplot as plt

from controllers.base.deepc import dpc_data
from controllers.base. deepc_predictor import DeePCPredictor
from controllers.data_processing import contextual_sampling, random_sampling
from controllers.drone.configs import drone_ddpc_config
from controllers.helpers import read_data, make_input_output_matrices
from controllers.drone.drone_data_processing import normalize_drone_data, normalize_drone_trajectory, denormalize_drone_trajectory


def main():
    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/drone')
                     if f.startswith('inputs_outputs') and f.endswith('.csv')]
    # data_matrix = read_data(f'data/drone/inputs_outputs{max(numbers_filenames)}.csv')
    data_matrix = read_data(f'data/drone/inputs_outputs8.csv')

    config = drone_ddpc_config()

    training_size = floor(0.6 * len(data_matrix))
    # training_size = len(data_matrix)
    # training_size = 500

    training_input_matrix, training_output_matrix = make_input_output_matrices(data_matrix[:training_size, :],
                                                                               config.INITIALIZATION_HORIZON,
                                                                               config.PREDICTION_HORIZON, number_of_inputs=config.NUM_INPUTS)
    # DeePC Normalize initial positions to always be [0, 0]
    #training_output_matrix = normalize_drone_data(training_output_matrix, config.INITIALIZATION_HORIZON, config.NUM_OUTPUTS)
    test_input_matrix, test_output_matrix = make_input_output_matrices(data_matrix[training_size:, :],
                                                                               config.INITIALIZATION_HORIZON,
                                                                               config.PREDICTION_HORIZON, number_of_inputs=config.NUM_INPUTS)

    data = dpc_data(training_input_matrix, training_output_matrix)

    predictor = DeePCPredictor(data, config)

    shuffled_indices = np.random.permutation(test_output_matrix.shape[1])

    for i in shuffled_indices:
        initial_inputs = test_input_matrix[:config.NUM_INPUTS*config.INITIALIZATION_HORIZON, i]
        initial_outputs = test_output_matrix[:config.NUM_OUTPUTS*config.INITIALIZATION_HORIZON, i]
        future_inputs = test_input_matrix[config.NUM_INPUTS*config.INITIALIZATION_HORIZON:, i]
        measured_outputs = test_output_matrix[config.NUM_OUTPUTS * config.INITIALIZATION_HORIZON:, i]

        normalized_initial_outputs = deepcopy(initial_outputs)
        normalized_initial_outputs = normalized_initial_outputs.reshape(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON, order='F')

        #x0 = initial_outputs[-3:]
        #normalized_initial_outputs = normalize_drone_trajectory(normalized_initial_outputs, x0)

        if config.SAMPLING == "contextual":
            selected_indices = contextual_sampling(training_output_matrix[:config.INITIALIZATION_HORIZON*config.NUM_OUTPUTS], normalized_initial_outputs.T.ravel(), 100)
            data.input_matrix = training_input_matrix[:, selected_indices]
            data.output_matrix = training_output_matrix[:, selected_indices]
        else:
            data.input_matrix = training_input_matrix
            data.output_matrix = training_output_matrix

        #data.input_matrix, data.output_matrix = random_sampling(data.input_matrix, data.output_matrix, 100)

        predictor = DeePCPredictor(data, config)

        predicted_outputs, g = predictor.predict_outputs(initial_inputs, normalized_initial_outputs, future_inputs)
        #predicted_outputs = denormalize_drone_trajectory(predicted_outputs, x0)

        plot_trajectories(initial_outputs, measured_outputs, predicted_outputs, config.PREDICTION_HORIZON, label_suffix=f" (Iteration {i})")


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

if __name__ == "__main__":
    main()
