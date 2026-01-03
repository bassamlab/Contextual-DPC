import logging
import numpy as np
import cvxpy
from typing import Optional, Tuple

class DroneMPCplanner:
    def __init__(self, dynamics_matrices, cfg, logger: Optional[logging.Logger] = None, data_logger: Optional[logging.Logger] = None):
        """
        dynamics_matrices: dict -- must contain keys "A", "B", "C", etc. for your drone model
        cfg: config object (same structure as for DPC)
        logger: logging.Logger for run-scoped logging
        data_logger: logging.Logger for stats log
        """
        self.cfg = cfg
        self.ctrl = self.cfg.controller
        self.logger = logger or logging.getLogger(__name__)
        self.data_logger = data_logger or logging.getLogger(__name__)

        # Store model matrices (user supplies them)
        self.A = dynamics_matrices.get("A")
        self.B = dynamics_matrices.get("B")
        self.C = dynamics_matrices.get("C", None)
        self.D = dynamics_matrices.get("D", None)

        self.nx = self.A.shape[0]              # state dimension
        self.nu = self.B.shape[1]              # input dimension
        self.ny = self.C.shape[0] if self.C is not None else self.nx # output dimension

        self.logger.debug("DroneMPC initialized", extra={
            "A_shape": self.A.shape,
            "B_shape": self.B.shape,
            "C_shape": self.C.shape if self.C is not None else None,
            "D_shape": self.D.shape if self.D is not None else None,
        })


    #todo
    # - add control constraints
    # - add angle constraints
    # - add normalization between radial inputs vs thrust input
    def plan(self, initial_state, reference_trajectory, sim_step=None, sim_time=None):
        N = self.ctrl.prediction_horizon
        nx, nu = self.nx, self.nu

        # Track position and velocity
        self.C = np.hstack((np.eye(6), np.zeros((6, self.nx - 6))))
        Q = np.diag([1e4, 1e4, 1e10, 1, 1, 1])  # Larger penalty on position
        R = np.diag([0.1,0.1,0.1, 1e-10]) #have less restriction on thrust

        # Expand reference trajectory to (6, N): first 3 rows position, last 3 rows velocity (zero)
        ref = np.zeros((6, N))
        ref[0:3, :] = reference_trajectory  # shape (3, N)
        # ref[3:6, :] already zero

        x = cvxpy.Variable((nx, N + 1))
        u = cvxpy.Variable((nu, N))

        cost = 0
        constraints = [x[:, 0] == initial_state]

        # === Constraint bounds (tune as needed) ===
        # Thrust bounds (in Newtons)
        min_thrust = 0.0
        max_thrust = 2 * 0.027* 9.8  # 2x hover thrust

        # Angle bounds (in radians)
        max_roll = np.deg2rad(45)  # 45 degrees
        max_pitch = np.deg2rad(45)  # 45 degrees


        for k in range(N):
            y_k = self.C @ x[:, k]
            ref_k = ref[:, k]
            cost += cvxpy.quad_form(y_k - ref_k, Q)
            cost += cvxpy.quad_form(u[:, k], R)
            constraints += [x[:, k + 1] == self.A @ x[:, k] + self.B @ u[:, k]]

            # === Control input constraints ===
            constraints += [u[0, k] >= min_thrust, u[0, k] <= max_thrust]  # thrust
            # If you want to constrain torque inputs, add constraints for u[1, k], u[2, k], u[3, k] here

            # === State constraints for roll/pitch angles ===
            constraints += [x[6, k] >= -max_roll, x[6, k] <= max_roll]     # roll
            constraints += [x[7, k] >= -max_pitch, x[7, k] <= max_pitch]   # pitch

        # Terminal cost: use last reference step
        y_N = self.C @ x[:, N]
        cost += cvxpy.quad_form(y_N - ref[:, -1], Q)

        prob = cvxpy.Problem(cvxpy.Minimize(cost), constraints)
        prob.solve(solver=cvxpy.OSQP, verbose=self.ctrl.debug, warm_start=True)
        if prob.status in [cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE]:
            return u.value, x.value
        else:
            self.logger.warning("MPC did not find optimal solution",
                                extra={"status": prob.status, "sim_step": sim_step, "sim_time": sim_time})
            return None, None