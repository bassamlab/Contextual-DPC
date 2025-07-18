import os
from copy import deepcopy
from math import floor

import numpy as np
from matplotlib import pyplot as plt

from controllers.base.deepc import dpc_data
from controllers.base. deepc_predictor import DeePCPredictor
from controllers.vehicle.configs import deepc_config_angle
from controllers.helpers import read_data, make_input_output_matrices, normalize_positions, normalize_heading_angle, \
    normalize_trajectory, denormalize_trajectory


def main():
    numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/vehicle')
                     if f.startswith('inputs_outputs') and f.endswith('.csv')]
    data_matrix = read_data(f'data/vehicle/inputs_outputs{max(numbers_filenames)}.csv')

    config = deepc_config_angle()

    training_size = floor(0.5 * len(data_matrix))
    # training_size = len(data_matrix)
    # training_size = 500



    training_input_matrix, training_output_matrix = make_input_output_matrices(data_matrix[:training_size, :],
                                                                               config.INITIALIZATION_HORIZON,
                                                                               config.PREDICTION_HORIZON)
    # DeePC Normalize initial positions to always be [0, 0]
    training_output_matrix = normalize_positions(training_output_matrix)
    # DeePC Normalize initial yaw to always be 0
    training_output_matrix = normalize_heading_angle(training_output_matrix)
    test_input_matrix, test_output_matrix = make_input_output_matrices(data_matrix[training_size:, :],
                                                                               config.INITIALIZATION_HORIZON,
                                                                               config.PREDICTION_HORIZON)

    data = dpc_data(training_input_matrix, training_output_matrix)

    predictor = DeePCPredictor(data, config)

    for i in range(5):
        initial_inputs = test_input_matrix[:config.NUM_INPUTS*config.INITIALIZATION_HORIZON, i]
        initial_outputs = test_output_matrix[:config.NUM_OUTPUTS*config.INITIALIZATION_HORIZON, i]
        future_inputs = test_input_matrix[config.NUM_INPUTS*config.INITIALIZATION_HORIZON:, i]
        measured_outputs = test_output_matrix[config.NUM_OUTPUTS * config.INITIALIZATION_HORIZON:, i]

        normalized_initial_outputs = deepcopy(initial_outputs)
        normalized_initial_outputs = normalized_initial_outputs.reshape(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON, order='F')

        x0 = normalized_initial_outputs[:,-1]

        normalized_initial_outputs = normalize_trajectory(normalized_initial_outputs, x0)

        predicted_outputs, g = predictor.predict_outputs(initial_inputs, normalized_initial_outputs, future_inputs)
        predicted_outputs = denormalize_trajectory(predicted_outputs, x0)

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

    x_init = initial_outputs[0::4][:horizon]
    y_init = initial_outputs[1::4][:horizon]

    x_meas = measured_outputs[0::4]
    y_meas = measured_outputs[1::4]

    x_pred = predicted_outputs[0]
    y_pred = predicted_outputs[1]

    plt.figure(figsize=(8, 6))
    plt.plot(x_init, y_init, 'bo-', label=f"Initial Trajectory{label_suffix}")
    plt.plot(x_meas, y_meas, 'gx-', label=f"Measured Trajectory{label_suffix}")
    plt.plot(x_pred, y_pred, 'r.--', label=f"Predicted Trajectory{label_suffix}")

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Trajectory Comparison")
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
