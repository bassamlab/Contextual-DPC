from dataclasses import dataclass, field
import numpy as np

@dataclass
class drone_ddpc_config:
    NUM_OUTPUTS: int = 3  # length of kinematic state vector: z = [x, y, v, yaw]
    NUM_INPUTS: int = 4  # length of input vector: u = = [steering speed, acceleration]
    PREDICTION_HORIZON: int = 10  # finite time horizon length kinematic
    INITIALIZATION_HORIZON: int = 10  # number of past inputs and outputs used for implicit state estimation
    NUM_TRAJ = 100  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([1.1, 1.1, 1.1, 0.0])
    )  # input cost matrix, penalty for inputs - [accel, steering_speed]
    R_DK: list = field(
        default_factory=lambda: np.diag([1.1, 1.1, 1.1, 1.])
    )  # input difference cost matrix, penalty for change of inputs - [accel, steering_speed]
    Q_K: list = field(
        default_factory=lambda: np.diag([10, 10, 10])
    )  # state error cost matrix, for the the next (T) prediction time steps [x, y, v, yaw]
    Q_FK: list = field(
        default_factory=lambda: np.diag([10, 10, 10])
    )  # final state error matrix, penalty  for the final state constraints: [x, y, v, yaw]
    LAMBDA_G: float = .1  # Weight for regularization of g
    LAMBDA_SIGMA: float = 100  # Weight for slack variable sigma
    #FILEPATH = "data/paper/inputs_outputs1.csv"
    SAMPLING = "contextual"
    DEBUG = False
    VERBOSE = False