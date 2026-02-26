# General
from copy import deepcopy
from typing import Optional, Tuple
import os  # ADD THIS

import cvxpy
import numpy as np

# controller
from controller.base.predictive_controller import PredictiveControllerWeights
from controller.base.mpc import MPCInitialCondition
from controller.base.linear_mpc import LinearMPC
from dataset.data_processing.matrix_ops import (
    get_nparray_from_matrix,
)
from dataset.alignment import get_align_fcn, get_unalign_fcn

# plot imports
import matplotlib

from model.affine_model import AffineModel

matplotlib.use('Agg')  # MOVE THIS BEFORE importing pyplot
import matplotlib.pyplot as plt

from dataset.normalization import get_normalize_trajectory_fcn, get_denormalize_trajectory_fcn
from dataset.trajectory_dataset import TrajectoryDataset
# logging imports
from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger
import logging
topic = 'vehicle_kmpc' # topic for logger

class VehicleKMPC:
    def __init__(self, cfg, data_logger: Optional[DataLogger] = None):
        self.cfg = cfg
        self.ctrl = self.cfg.controller
        self.debug_save_dir = "/tmp/kmpc_debug"
        if os.path.exists(self.debug_save_dir):
            import shutil
            shutil.rmtree(self.debug_save_dir)
        os.makedirs(self.debug_save_dir, exist_ok=True)

        self.log = logging.getLogger(topic)
        self.data_logger = data_logger
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None
        self.predicted_x = None
        self.predicted_y = None
        self.waypoints = None

        # Building weight matrices
        self.output_dim = self.ctrl.num_outputs
        self.q_k = np.array(self.ctrl.q_k)
        self.q_fk = np.array(self.ctrl.q_fk)
        self.r_k = np.array(self.ctrl.r_k)
        self.r_dk = np.array(self.ctrl.r_dk)

        self.weights = PredictiveControllerWeights(
            q_k=self.q_k,
            q_fk=self.q_fk,
            r_k=self.r_k,
            r_dk=self.r_dk,
        )


        # ---- bounds for constraints (always derived from controller config) ----
        u_min = np.asarray(self.ctrl.u_min, dtype=float)  # [accl, delta]
        u_max = np.asarray(self.ctrl.u_max, dtype=float)
        y_min = np.asarray(self.ctrl.y_min, dtype=float)  # [x, y, v, yaw] (or longer if you extend outputs)
        y_max = np.asarray(self.ctrl.y_max, dtype=float)

        # delta rate bound: env acts on steering *velocity*, but DPC uses steering *angle* (delta)
        action_dt = float(getattr(getattr(self.ctrl, "action_interface", {}), "dt", 0.1))
        steerv_max = float(getattr(getattr(self.ctrl, "action_interface", {}), "steerv_max", 3.141592653589793))
        max_delta_step = steerv_max * action_dt  # |delta_k - delta_{k-1}| per control step

        
        self.u_min = u_min
        self.u_max = u_max
        self.y_min = y_min[: self.output_dim]
        self.y_max = y_max[: self.output_dim]
        self.max_delta_step = max_delta_step

        model = AffineModel()

        # Pass the logger into the DPC implementation so it logs to the run-scoped file
        self.linear_mpc = LinearMPC(
            model=model,
            config=self.cfg,
            output_dim=self.output_dim,
            weights=self.weights,
            constraint_callback=self.vehicle_constraints,
            data_logger=self.data_logger,
        )
        self.log.debug("VehicleKMPC created and LinearMPC instance initialized")

    @staticmethod
    def pad_reference_trajectory(reference_trajectory: np.ndarray, num_outputs: int) -> np.ndarray:
        T = reference_trajectory.shape[1]
        if reference_trajectory.shape[0] > num_outputs:
            raise ValueError(f"Reference trajectory has too many rows: {reference_trajectory.shape[0]} > {num_outputs}")
        if reference_trajectory.shape[0] < num_outputs:
            pad = np.zeros((num_outputs - reference_trajectory.shape[0], T))
            reference_trajectory = np.vstack([reference_trajectory, pad])
        return reference_trajectory

    def plan(
        self,
        initial_state: np.ndarray,
        reference_trajectory: np.ndarray,
        ctrl_step: Optional[int] = None,
        sim_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Added optional sim_step and sim_time which will be forwarded to DPC.solve_dpc_problem and included in logs.
        """
        reference_trajectory = self.pad_reference_trajectory(reference_trajectory, self.output_dim)
        self.ref_path = deepcopy(reference_trajectory)

        initial_state = np.array(initial_state)
        self.log.debug("Plan called", extra={
            "reference_shape": getattr(reference_trajectory, "shape", None),
            "sim_step": ctrl_step, "sim_time": sim_time,
        })

        # call solver (DPC) and forward sim metadata
        self.log.debug(
            "Calling DPC.solve_dpc_problem",
            extra={"reference_shape": getattr(reference_trajectory, "shape", None), "sim_step": ctrl_step,
                   "sim_time": sim_time})

        # build intial state
        initial_condition = MPCInitialCondition(initial_state)

        # Call the solver directly and let unexpected exceptions propagate so real bugs aren't swallowed.
        result = self.linear_mpc.solve(
            reference_trajectory, initial_condition, sim_step=ctrl_step, sim_time=sim_time
        )

        # Handle solver signalling failure via None (or tuple containing None) with a fallback.

        inputs, outputs = result

        accl = get_nparray_from_matrix(inputs[0, :])
        steer = get_nparray_from_matrix(inputs[1, :])

        x = get_nparray_from_matrix(outputs[0, :])
        y = get_nparray_from_matrix(outputs[1, :])
        v = get_nparray_from_matrix(outputs[2, :])
        yaw = get_nparray_from_matrix(outputs[3, :])

        self.predicted_x = x
        self.predicted_y = y

        try:
            self.log.info("Planner returned prediction heads", extra={
                "accl": accl[:5].tolist() if hasattr(accl, "__len__") else None,
                "steer": steer[:5].tolist() if hasattr(steer, "__len__") else None,
                "sim_step": ctrl_step,
                "sim_time": sim_time,
            })
        except Exception:
            self.log.warning("Failed to log prediction head")

        return accl, steer, x, y, v, yaw


    def vehicle_constraints(self, inputs, outputs):
        """
        Constraints in the SAME coordinate system as `inputs/outputs` entering the solver
        """
        constraints = []

        # inputs = [accl, delta]
        accl = inputs[0, :]
        delta = inputs[1, :]

        # 1) steering angle rate constraint in "delta per control step"
        constraints += [cvxpy.abs(cvxpy.diff(delta)) <= self.max_delta_step]

        # 2) input bounds
        constraints += [accl >= self.u_min[0], accl <= self.u_max[0]]
        constraints += [delta >= self.u_min[1], delta <= self.u_max[1]]

        # 3) output bounds (x,y,v,yaw) according to y_min/y_max
        for k in range(self.output_dim):
            constraints += [outputs[k, :] >= self.y_min[k], outputs[k, :] <= self.y_max[k]]

        return constraints