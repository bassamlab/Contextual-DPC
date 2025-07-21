from dataclasses import dataclass, field
import numpy as np

@dataclass
class drone_ddpc_config:
    NUM_OUTPUTS: int = 3  # length of kinematic state vector: z = [x, y, v, yaw]
    NUM_INPUTS: int = 4  # length of input vector: u = = [steering speed, acceleration]
    PREDICTION_HORIZON: int = 10  # finite time horizon length kinematic
    INITIALIZATION_HORIZON: int = 10  # number of past inputs and outputs used for implicit state estimation
    NUM_TRAJ = 1000  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([1.1, 1.1, 1.1, 0.])
    )  # input cost matrix, penalty for inputs - [roll, pitch, yaw, thrust]
    R_DK: list = field(
        default_factory=lambda: np.diag([1.1, 1.1, 1.1, 0.])
    )  # input difference cost matrix, penalty for change of inputs - [roll, pitch, yaw, thrust]
    Q_K: list = field(
        default_factory=lambda: np.diag([10, 10, 10])
    )  # state error cost matrix, for the next (T) prediction time steps [x, y, z]
    Q_FK: list = field(
        default_factory=lambda: np.diag([10, 10, 10])
    )  # final state error matrix, penalty for the final state constraints: [x, y, z]
    LAMBDA_G: float = 1000.1  # Weight for regularization of g
    LAMBDA_SIGMA: float = 1000000 # Weight for slack variable sigma
    #FILEPATH = "data/paper/inputs_outputs1.csv"
    SAMPLING = "contextual"
    NORMALIZATION = True
    ALIGNMENT = False
    DEBUG = False
    VERBOSE = False