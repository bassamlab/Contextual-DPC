import numpy as np
import pytest
from controllers.base.dpc_predictor import DPCPredictor, DeepcData,DPCConfig


class DummyConfig(DPCConfig):
    NUM_INPUTS = 4
    NUM_OUTPUTS = 3
    INITIALIZATION_HORIZON = 2
    PREDICTION_HORIZON = 5
    LAMBDA_G = 1.0
    LAMBDA_SIGMA = 1.0
    NUM_TRAJ = 10
    DEBUG = False


def test_predict_outputs_shape():
    # Set up fake matrices (sizes should match config and DeePC expectations)
    config = DummyConfig()
    N = 20  # Number of columns/trajectories
    input_matrix = np.random.randn(
        config.NUM_INPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON), N
    )
    output_matrix = np.random.randn(
        config.NUM_OUTPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON), N
    )
    data = DeepcData(input_matrix, output_matrix)
    predictor = DPCPredictor(data, config)

    # Correctly shaped test inputs
    initial_inputs = np.random.randn(config.NUM_INPUTS * config.INITIALIZATION_HORIZON)
    normalized_outputs = np.random.randn(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON)
    future_inputs = np.random.randn(config.NUM_INPUTS * config.PREDICTION_HORIZON)

    predicted_outputs, g = predictor.predict_outputs(initial_inputs, normalized_outputs, future_inputs)

    assert predicted_outputs.shape == (config.NUM_OUTPUTS, config.PREDICTION_HORIZON)
    assert g.shape[0] == input_matrix.shape[1]


def test_predict_outputs_wrong_shape():
    config = DummyConfig()
    N = 20
    input_matrix = np.random.randn(
        config.NUM_INPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON), N
    )
    output_matrix = np.random.randn(
        config.NUM_OUTPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON), N
    )
    data = DeepcData(input_matrix, output_matrix)
    predictor = DPCPredictor(data, config)

    # Wrong initial_inputs shape
    initial_inputs = np.random.randn(config.NUM_INPUTS * config.INITIALIZATION_HORIZON + 1)
    normalized_outputs = np.random.randn(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON)
    future_inputs = np.random.randn(config.NUM_INPUTS * config.PREDICTION_HORIZON)

    # Should handle error or raise
    with pytest.raises(Exception):
        _ = predictor.predict_outputs(initial_inputs, normalized_outputs, future_inputs)
