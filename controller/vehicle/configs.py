from dataclasses import dataclass, field
import numpy as np


@dataclass
class vehicle_dpc_config:
    NUM_OUTPUTS: int = (
        4  # length of kinematic state vector: z = [x, y, v, yaw]
    )
    NUM_INPUTS: int = (
        2  # length of input vector: u = = [steering speed, acceleration]
    )
    PREDICTION_HORIZON: int = 10  # finite time horizon length kinematic
    INITIALIZATION_HORIZON: int = (
        5  # number of past inputs and outputs used for implicit state
           # estimation
    )
    NUM_TRAJ = 30  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([0.01, 0.1])
    )  # input cost matrix, penalty for inputs - [accel, steering_speed]
    R_DK: list = field(
        default_factory=lambda: np.diag([0.01, 1])
    )  # input difference cost matrix, penalty for change of inputs - [accel, steering_speed]
    Q_K: list = field(
        default_factory=lambda: np.diag([1, 1, 0.1, 0.1])
    )  # state error cost matrix, for the the next (T) prediction time steps [x, y, v, yaw]
    Q_FK: list = field(
        default_factory=lambda: np.diag([1, 1, 0.1, 0.1])
    )  # final state error matrix, penalty  for the final state constraints: [x, y, v, yaw]
    LAMBDA_G: float = 0.1  # Weight for regularization of g
    LAMBDA_SIGMA: float = 0.01  # Weight for slack variable sigma
    N_IND_SEARCH: int = 20  # Search index number
    DTK: float = 0.1  # time step [s] kinematic
    # DLK: float = 0.03  # dist step [m] kinematic
    DLK: float = 0.2  # dist step [m] kinematic
    LENGTH: float = 0.58  # Length of the vehicle [m]
    WIDTH: float = 0.31  # Width of the vehicle [m]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # maximum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MAX_DSTEER: float = np.deg2rad(180.0)  # maximum steering speed [rad/s]
    MAX_SPEED: float = 9.0  # maximum speed [m/s]
    MIN_SPEED: float = 0.5  # minimum backward speed [m/s]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    # FILEPATH = "data/paper/inputs_outputs1.csv"
    SAMPLING = "contextual"
    SEED = 0
    ALIGNMENT = True
    NORMALIZATION = True
    CONTROL_AFFINE = True
    PERSISTENTLY_EXCITING = False
    PLOT_WINDOW_SIZE = (600, 600)
    CONDITION_NUMBER = True
    DEBUG = False
    VERBOSE = False
