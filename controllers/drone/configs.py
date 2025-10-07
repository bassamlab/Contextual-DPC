from dataclasses import dataclass, field
import numpy as np
from controllers.base.dpc_predictor import DPCConfig


#TODO implement into yaml run configurator (a lot of refactoring work and not necessary at this moment

@dataclass
class drone_dpc_config(DPCConfig):
    NUM_TRAJECTORIES: int = 1
    NUM_TRAJ: int = 1  # You can set other defaults as needed
    LAMBDA_G: float = 1.0
    LAMBDA_SIGMA: float = 1.0
    NUM_OUTPUTS: int = 3  # length of kinematic state vector: z = [x, y, v, yaw]
    NUM_INPUTS: int = 4  # length of input vector: u = = [steering speed, acceleration]
    PREDICTION_HORIZON: int = 6  # finite time horizon length kinematic
    INITIALIZATION_HORIZON: int = 3  # number of past inputs and outputs used for implicit state estimation

    DTK = 1/25 # Discretization time step
    # INITIALIZATION_HORIZON * NUM_INPUTS + (PREDICTION_HORIZON + INITIALIZATION_HORIZON)*NUM_INPUTS
    NUM_TRAJ = 200  # number of trajectories to sample from the data matrix
    R_K: list = field(
        default_factory=lambda: np.diag([0.1, 0.1, 0.1, 0.0]) #(NUM_INPUTS x NUM_INPUTS)
    )  # input cost matrix, penalty for inputs - [roll, pitch, yaw, thrust]
    R_DK: list = field(
        default_factory=lambda: np.diag([0.1, 0.1, 0.1, 0.0]) #(NUM_INPUTS x NUM_INPUTS)
    )  # input difference cost matrix, penalty for change of inputs - [roll, pitch, yaw, thrust]
    Q_K: list = field(
        default_factory=lambda: np.diag([1, 1, 1]) #(NUM_OUTPUTS x NUM_OUTPUTS)
    )  # state error cost matrix, for the next (T) prediction time steps [x, y, z]
    Q_FK: list = field(
        default_factory=lambda: np.diag([1, 1, 1]) #(NUM_OUTPUTS x NUM_OUTPUTS)
    )  # final state error matrix, penalty for the final state constraints: [x, y, z]
    LAMBDA_G = 10.1  # Regularization weight for g
    LAMBDA_SIGMA = 1e6  # Regularization weight for slack sigma
    SAMPLING = "contextual"  # Data sampling method
    NORMALIZATION = True  # Normalize data if True
    ALIGNMENT = True      # Align outputs if True
    CONTROL_AFFINE = True
    PERSISTENTLY_EXCITING = True
    DEBUG = False
    VERBOSE = False
