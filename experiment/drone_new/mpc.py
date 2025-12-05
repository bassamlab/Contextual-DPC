import numpy as np
from collections import deque
import copy
from experiment.drone_new.closed_loop_prediction import get_reference_horizon_segment
import numpy as np
from scipy.linalg import expm


CF2X_PARAMS = {
    "mass": 0.027,          # kg            <cf2x.urdf: mass value="0.027"/>
    "Ixx": 1.657e-5,        # kg*m^2        <cf2x.urdf: inertia ixx="1.657e-5"/>
    "Iyy": 1.657e-5,        # kg*m^2        <cf2x.urdf: inertia iyy="1.657e-5"/>
    "Izz": 2.926e-5,        # kg*m^2        <cf2x.urdf: inertia izz="2.926e-5"/>
    "arm": 0.039,           # meters        <cf2x.urdf: property name="arm" value="0.039"/>
    "g": 9.8,                # m/s^2         (MRAC.py and general usage)
    "kf": 3.16e-10,         #Ns^2 thrust coefficient
    "km": 7.94e-12          #Nms^2momentum (drag) coefficient
}

def discretize_dynamics(A, B, Ts, method='expm'):
    n = A.shape[0]
    if method == 'expm':
        M = np.block([
            [A, B],
            [np.zeros((B.shape[1], A.shape[0] + B.shape[1]))]
        ])
        Md = expm(M * Ts)
        A_d = Md[:n, :n]
        B_d = Md[:n, n:]
    else:
        A_d = np.eye(n) + A * Ts
        B_d = B * Ts
    return A_d, B_d

def quadrotor_linearized_matrices(params, Ts=0.02):
    m, g, kf, km, l = params['mass'], params['g'], params['kf'], params['km'], params['arm']
    Jx, Jy, Jz = params['Ixx'], params['Iyy'], params['Izz']

    nx = 12
    nu = 4

    A = np.zeros((12, 12))
    # position dynamics
    A[0:3, 3:6] = np.eye(3)
    # linear acceleration coupling with small angles
    A[3:6, 6:9] = np.array([[0, g, 0],
                             [-g, 0, 0],
                             [0, 0, 0]])
    # angular rate dynamics
    A[6:9, 9:12] = np.eye(3)

    # Control input matrix
    B = np.zeros((12, 4))
    B[5, :] = kf / m  # thrust affects z acceleration equally
    B[9:12, :] = np.array([
        [0,  l*kf/Jx, 0, -l*kf/Jx],
        [-l*kf/Jy, 0,  l*kf/Jy, 0],
        [km/Jz, -km/Jz, km/Jz, -km/Jz]
    ])

    # Discretize
    A_d, B_d = discretize_dynamics(A, B, Ts)
    # Track only position? C = np.eye(3, nx)
    C = np.eye(nx)
    D = np.zeros((nx, nu))

    return A_d, B_d, C, D

from experiment.base_drone_experiment import BaseDroneExperiment
from controllers.DroneMPC.DroneMPC import DroneMPCplanner

class MPC(BaseDroneExperiment):
    name = "MPC"

    def setup_data_and_planner(self):
        # Discretize model for simulation timestep
        A, B, C, D = quadrotor_linearized_matrices(CF2X_PARAMS,Ts = 1/self.cfg.experiment.control_freq_hz,)
        self.planner = DroneMPCplanner(
            dynamics_matrices={"A": A, "B": B, "C": C, "D": D},
            cfg=self.cfg,
            logger=self.run_logger,
            data_logger=self.data_logger
        )

        self.initial_inputs = [deque(maxlen=self.cfg.controller.initialization_horizon) for _ in
                               range(self.cfg.controller.num_inputs)]
        self.initial_outputs = [deque(maxlen=self.cfg.controller.initialization_horizon) for _ in
                                range(self.cfg.controller.num_outputs)]

        self.mpc_plan_counter = 0
        self.mpc_u_seq = None
        self.mpc_x_seq = None


    def main_step_control(self, i: int, j: int, obs, action: np.ndarray) -> None:
        # If no current plan or plan exhausted, replan
        if self.mpc_u_seq is None or self.mpc_plan_counter >= self.cfg.controller.prediction_horizon:
            x_pos = obs[j][0:3]
            rpy = obs[j][7:10]
            x_dot = obs[j][10:13]
            ang_vel = obs[j][13:16]
            initial_state = np.hstack([x_pos, rpy, x_dot, ang_vel])

            N = self.cfg.controller.prediction_horizon
            reference_traj = get_reference_horizon_segment(
                global_path=copy.deepcopy(self.TARGET_POS[j]),
                start_idx=self.wp_counters[j],
                horizon=self.cfg.controller.prediction_horizon,
                num_outputs=(self.cfg.controller.num_outputs),
            )
            u_seq, x_seq = self.planner.plan(initial_state, reference_traj, sim_step=i,
                                             sim_time=i / self.env.CTRL_FREQ)
            if u_seq is not None and x_seq is not None:
                self.mpc_u_seq = u_seq
                self.mpc_x_seq = x_seq
                self.mpc_plan_counter = 0
            else:
                # fallback
                self.mpc_u_seq = np.zeros((self.cfg.controller.num_inputs, N))
                self.mpc_x_seq = np.zeros((12, N + 1))
                self.mpc_plan_counter = 0

        # Use value from stored plan
        control = self.mpc_u_seq[:, self.mpc_plan_counter]
        thrust = CF2X_PARAMS['mass']*CF2X_PARAMS['g']*1.4e5 + control[0]
        tau_x = control[1]
        tau_y = control[2]
        tau_z = control[3]
        target_rpy = np.array([tau_x, tau_y, tau_z])

        self.mpc_plan_counter += 1
        return target_rpy, thrust