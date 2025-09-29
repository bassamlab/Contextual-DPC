from dataclasses import dataclass, field
import numpy as np

#TODO impelment yaml run configurator

@dataclass
class drone_dpc_config:
    NUM_OUTPUTS: int = (
        3  # length of kinematic state vector: z = [x, y, v, yaw]
    )
    NUM_INPUTS: int = (
        4  # length of input vector: u = = [steering speed, acceleration]
    )
    PREDICTION_HORIZON: int = 6  # finite time horizon length kinematic
    INITIALIZATION_HORIZON: int = (
        3  # number of past inputs and outputs used for implicit state
           # estimation
    )
    DTK = 1/25
    # NUM_TRAJ =
    # INITIALIZATION_HORIZON * NUM_INPUTS + (PREDICTION_HORIZON + INITIALIZATION_HORIZON)*NUM_INPUTS
    NUM_TRAJ = 200  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([0.1, 0.1, 0.1, 0.0])
    )  # input cost matrix, penalty for inputs - [roll, pitch, yaw, thrust]
    R_DK: list = field(
        default_factory=lambda: np.diag([0.1, 0.1, 0.1, 0.0])
    )  # input difference cost matrix, penalty for change of inputs - [roll, pitch, yaw, thrust]
    Q_K: list = field(
        default_factory=lambda: np.diag([1, 1, 1])
    )  # state error cost matrix, for the next (T) prediction time steps [x, y, z]
    Q_FK: list = field(
        default_factory=lambda: np.diag([1, 1, 1])
    )  # final state error matrix, penalty for the final state constraints: [x, y, z]
    LAMBDA_G: float = 10.1  # Weight for regularization of g
    LAMBDA_SIGMA: float = 1000000  # Weight for slack variable sigma
    # FILEPATH = "data/paper/inputs_outputs1.csv"
    SAMPLING = "contextual"
    NORMALIZATION = True
    ALIGNMENT = True
    CONTROL_AFFINE = True
    PERSISTENTLY_EXCITING = True
    DEBUG = False
    VERBOSE = False
