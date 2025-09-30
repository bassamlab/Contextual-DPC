import numpy as np
import pytest
from types import SimpleNamespace

from controllers.base.dpc import DPC, dpc_data

# Dummy config for testing
class DummyConfig:
    NUM_INPUTS = 2
    NUM_OUTPUTS = 3
    INITIALIZATION_HORIZON = 4
    PREDICTION_HORIZON = 5
    NUM_TRAJ = 12
    R_K = np.eye(NUM_INPUTS)
    R_DK = np.eye(NUM_INPUTS)
    Q_K = np.eye(NUM_OUTPUTS)
    Q_FK = np.eye(NUM_OUTPUTS)
    LAMBDA_G = 1.0
    LAMBDA_SIGMA = 1.0
    SAMPLING = "random"
    PERSISTENTLY_EXCITING = False
    VERBOSE = False
    DEBUG = False

@pytest.fixture
def dpc_controller():
    config = DummyConfig()
    # Build dummy data matrices of correct shape
    input_matrix = np.random.randn(
        config.NUM_INPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON),
        config.NUM_TRAJ
    )
    output_matrix = np.random.randn(
        config.NUM_OUTPUTS * (config.INITIALIZATION_HORIZON + config.PREDICTION_HORIZON),
        config.NUM_TRAJ
    )
    data = dpc_data(input_matrix=input_matrix, output_matrix=output_matrix)
    return DPC(data, config=config, debug=False)

def test_solve_dpc_problem_shapes(dpc_controller):
    config = dpc_controller.config
    # Prepare dummy reference trajectory and initial conditions
    reference_trajectory = np.random.randn(config.NUM_OUTPUTS, config.PREDICTION_HORIZON)
    initial_inputs = np.random.randn(config.NUM_INPUTS, config.INITIALIZATION_HORIZON)
    initial_outputs = np.random.randn(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON)

    future_inputs, future_outputs, trajectory_weights, output_matrix_past, output_matrix_future = dpc_controller.solve_dpc_problem(
        reference_trajectory, initial_inputs, initial_outputs
    )

    # Check output shapes
    assert future_inputs.shape == (config.NUM_INPUTS, config.PREDICTION_HORIZON)
    assert future_outputs.shape == (config.NUM_OUTPUTS, config.PREDICTION_HORIZON)
    assert trajectory_weights.shape[0] == config.NUM_TRAJ
    assert output_matrix_past.shape == (config.NUM_OUTPUTS * config.INITIALIZATION_HORIZON, config.NUM_TRAJ)
    assert output_matrix_future.shape == (config.NUM_OUTPUTS * config.PREDICTION_HORIZON, config.NUM_TRAJ)

def test_solve_dpc_problem_returns_none_on_fail(monkeypatch, dpc_controller):
    # Patch 'solve' to do nothing
    monkeypatch.setattr(
        dpc_controller.dpc_problem, "solve", lambda *a, **kw: None
    )
    # Patch 'status' property to always return 'infeasible'
    type(dpc_controller.dpc_problem).status = property(lambda self: "infeasible")
    config = dpc_controller.config
    reference_trajectory = np.random.randn(config.NUM_OUTPUTS, config.PREDICTION_HORIZON)
    initial_inputs = np.random.randn(config.NUM_INPUTS, config.INITIALIZATION_HORIZON)
    initial_outputs = np.random.randn(config.NUM_OUTPUTS, config.INITIALIZATION_HORIZON)

    future_inputs, future_outputs, *_ = dpc_controller.solve_dpc_problem(
        reference_trajectory, initial_inputs, initial_outputs
    )
    assert future_inputs is None or future_outputs is None