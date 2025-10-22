# MIT License
#
# Copyright (c) Julius Beerwerth
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
Data-driven Predictive waypoint tracker

Author: Julius Beerwerth, Julius Tischbein
Last Modified: 2025-07-04
"""

from dataclasses import dataclass
import logging
from typing import Optional
import time
import io
import contextlib
from copy import deepcopy

import cvxpy
import numpy as np
from scipy.sparse import block_diag

from controllers.data_processing import (
    contextual_sampling,
    random_sampling,
    deterministic_leverage_score_sampling,
)

@dataclass
class dpc_data:
    input_matrix: np.ndarray
    output_matrix: np.ndarray

@dataclass
class DPCWeights:
    q_k: np.ndarray
    q_fk: np.ndarray
    r_k: np.ndarray
    r_dk: np.ndarray

class DPC:
    def __init__(
        self,
        data,
        config,
        output_dim,
        weights,
        constraint_callback=None,
        debug=False,
        logger: Optional[logging.Logger] = None,
        data_logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.data_logger = data_logger
        self.config = config
        self.output_dim = output_dim
        self.weights = weights
        self.data = data

        self.logger.debug("Initializing DPC instance", extra={"output_dim": output_dim})

        # Divide into past/future matrices
        self.full_input_matrix_past = self.data.input_matrix[
            : self.config.controller.initialization_horizon * self.config.controller.num_inputs
        ]
        self.full_input_matrix_future = self.data.input_matrix[
            self.config.controller.initialization_horizon * self.config.controller.num_inputs:
        ]
        self.full_output_matrix_past = self.data.output_matrix[
            : self.config.controller.initialization_horizon * self.output_dim
        ]
        self.full_output_matrix_future = self.data.output_matrix[
            self.config.controller.initialization_horizon * self.output_dim:
        ]

        self.debug = debug

        if constraint_callback is not None:
            self.constraint_callback = constraint_callback
        else:
            self.constraint_callback = self.default_constraint_callback

        self.logger.debug("Calling initialize_dpc_problem()")
        try:
            self.initialize_dpc_problem()
        except Exception:
            self.logger.exception("Failed to initialize DPC problem")
            raise
        self.logger.debug("initialize_dpc_problem() completed successfully")

        self.drawn_waypoints = []

    def initialize_dpc_problem(self):
        ctrl = self.config.controller

        self.logger.debug(
            "Initializing DPC cvxpy problem parameters",
            extra={
                "initialization_horizon": ctrl.initialization_horizon,
                "prediction_horizon": ctrl.prediction_horizon,
                "num_inputs": ctrl.num_inputs,
                "num_traj": ctrl.num_traj,
            },
        )

        # Variables and parameters (same as before)...
        self.future_inputs = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))
        self.future_ouputs = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))
        self.trajectory_weights = cvxpy.Variable(ctrl.num_traj)

        self.output_slack_past = cvxpy.Variable((self.output_dim, ctrl.initialization_horizon))
        self.input_slack_past = cvxpy.Variable((ctrl.num_inputs, ctrl.initialization_horizon))
        self.output_slack_future = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))
        self.input_slack_future = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))

        objective = 0.0
        constraints = []

        self.input_matrix_past = cvxpy.Parameter(
            (ctrl.initialization_horizon * ctrl.num_inputs, ctrl.num_traj)
        )
        self.input_matrix_past.value = np.zeros((ctrl.initialization_horizon * ctrl.num_inputs, ctrl.num_traj))

        self.input_matrix_future = cvxpy.Parameter(
            (ctrl.prediction_horizon * ctrl.num_inputs, ctrl.num_traj)
        )
        self.input_matrix_future.value = np.zeros((ctrl.prediction_horizon * ctrl.num_inputs, ctrl.num_traj))

        self.output_matrix_past = cvxpy.Parameter(
            (ctrl.initialization_horizon * self.output_dim, ctrl.num_traj)
        )
        self.output_matrix_past.value = np.zeros((ctrl.initialization_horizon * self.output_dim, ctrl.num_traj))

        self.output_matrix_future = cvxpy.Parameter(
            (ctrl.prediction_horizon * self.output_dim, ctrl.num_traj)
        )
        self.output_matrix_future.value = np.zeros((ctrl.prediction_horizon * self.output_dim, ctrl.num_traj))

        self.initial_inputs = cvxpy.Parameter((ctrl.num_inputs, ctrl.initialization_horizon))
        self.initial_inputs.value = np.zeros((ctrl.num_inputs, ctrl.initialization_horizon))

        self.initial_outputs = cvxpy.Parameter((self.output_dim, ctrl.initialization_horizon))
        self.initial_outputs.value = np.zeros((self.output_dim, ctrl.initialization_horizon))

        self.reference_trajectory = cvxpy.Parameter((self.output_dim, ctrl.prediction_horizon))
        self.reference_trajectory.value = np.zeros((self.output_dim, ctrl.prediction_horizon))

        R_block = block_diag(tuple([self.weights.r_k] * ctrl.prediction_horizon))
        Rd_block = block_diag(tuple([self.weights.r_dk] * (ctrl.prediction_horizon - 1)))

        Q_block = [self.weights.q_k] * (ctrl.prediction_horizon - 1)
        Q_block.append(self.weights.q_fk)
        Q_block = block_diag(tuple(Q_block))

        self.logger.debug("Constructed block diagonal weight matrices",
                          extra={
                              "R_block_shape": getattr(R_block, "shape", None),
                              "Rd_block_shape": getattr(Rd_block, "shape", None),
                              "Q_block_shape": getattr(Q_block, "shape", None),
                          })

        trajecetory_weight_penalty = ctrl.lambda_g
        output_slack_penalty = ctrl.lambda_sigma
        input_slack_penalty = ctrl.lambda_sigma

        objective += cvxpy.quad_form(cvxpy.vec(self.future_inputs), R_block)
        objective += cvxpy.quad_form(cvxpy.vec(self.future_ouputs) - cvxpy.vec(self.reference_trajectory), Q_block)
        objective += cvxpy.quad_form(cvxpy.vec(cvxpy.diff(self.future_inputs, axis=1)), Rd_block)
        objective += (
            trajecetory_weight_penalty
            * cvxpy.quad_form(self.trajectory_weights, np.diag(np.ones(ctrl.num_traj)))
            * ctrl.num_traj
        )
        objective += output_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.output_slack_past),
            np.diag(np.ones(self.output_dim * ctrl.initialization_horizon)),
        )
        objective += input_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.input_slack_past), np.diag(np.ones(ctrl.num_inputs * ctrl.initialization_horizon))
        )

        constraints += [
            self.input_matrix_past @ self.trajectory_weights == cvxpy.vec(self.initial_inputs),
            self.output_matrix_past @ self.trajectory_weights
            == cvxpy.vec(self.initial_outputs) + cvxpy.vec(self.output_slack_past),
            self.input_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_inputs),
            self.output_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_ouputs),
        ]

        constraints += [cvxpy.sum(self.trajectory_weights) == 1]

        try:
            ccb = self.constraint_callback(self.initial_inputs, self.initial_outputs, self.future_inputs, self.future_ouputs)
            constraints += ccb
            self.logger.debug("Applied constraint callback", extra={"callback_constraints_count": len(ccb)})
        except Exception:
            self.logger.exception("Constraint callback raised an exception")
            raise

        # sampling & parameter assignment (unchanged)...
        if ctrl.persistently_exciting:
            num_base_traj = (ctrl.initialization_horizon + ctrl.prediction_horizon) * ctrl.num_inputs
            self.selected_trajectory_count = ctrl.num_traj - num_base_traj
            selected_indices = deterministic_leverage_score_sampling(
                np.vstack([self.full_input_matrix_past, self.full_input_matrix_future]), num_base_traj
            )
            not_selected_indices = np.setdiff1d(np.arange(self.full_input_matrix_past.shape[1]), selected_indices)
            self.base_input_matrix_past = self.full_input_matrix_past[:, selected_indices]
            self.base_input_matrix_future = self.full_input_matrix_future[:, selected_indices]
            self.base_output_matrix_past = self.full_output_matrix_past[:, selected_indices]
            self.base_output_matrix_future = self.full_output_matrix_future[:, selected_indices]
            self.full_input_matrix_past = self.full_input_matrix_past[:, not_selected_indices]
            self.full_output_matrix_past = self.full_output_matrix_past[:, not_selected_indices]
            self.full_input_matrix_future = self.full_input_matrix_future[:, not_selected_indices]
            self.full_output_matrix_future = self.full_output_matrix_future[:, not_selected_indices]
            self.logger.debug(
                "Applied persistently_exciting slicing",
                extra={"num_selected": len(selected_indices), "remaining": self.full_input_matrix_past.shape[1]},
            )
        else:
            self.selected_trajectory_count = ctrl.num_traj

        if ctrl.sampling == "random":
            selected_indices = random_sampling(
                np.vstack(
                    [
                        self.full_input_matrix_past,
                        self.full_output_matrix_past,
                        self.full_input_matrix_future,
                        self.full_output_matrix_future,
                    ]
                ),
                self.selected_trajectory_count,
            )
            self.logger.debug("Random sampling selected indices", extra={"count": len(selected_indices)})
        elif ctrl.sampling == "leverage":
            selected_indices = deterministic_leverage_score_sampling(
                np.vstack(
                    [
                        self.full_input_matrix_past,
                        self.full_output_matrix_past,
                        self.full_input_matrix_future,
                        self.full_output_matrix_future,
                    ]
                ),
                self.selected_trajectory_count,
            )
            self.logger.debug("Leverage sampling selected indices", extra={"count": len(selected_indices)})
        else:
            selected_indices = np.arange(self.selected_trajectory_count)
            self.logger.debug("No sampling: using full selection", extra={"count": len(selected_indices)})

        try:
            if ctrl.persistently_exciting:
                self.input_matrix_past.value = np.hstack([self.base_input_matrix_past, self.full_input_matrix_past[:, selected_indices]])
                self.input_matrix_future.value = np.hstack([self.base_input_matrix_future, self.full_input_matrix_future[:, selected_indices]])
                self.output_matrix_past.value = np.hstack([self.base_output_matrix_past, self.full_output_matrix_past[:, selected_indices]])
                self.output_matrix_future.value = np.hstack([self.base_output_matrix_future, self.full_output_matrix_future[:, selected_indices]])
            else:
                self.input_matrix_past.value = self.full_input_matrix_past[:, selected_indices]
                self.input_matrix_future.value = self.full_input_matrix_future[:, selected_indices]
                self.output_matrix_past.value = self.full_output_matrix_past[:, selected_indices]
                self.output_matrix_future.value = self.full_output_matrix_future[:, selected_indices]

            self.logger.debug("Parameter matrices assigned values", extra={
                "input_matrix_past_shape": getattr(self.input_matrix_past.value, "shape", None),
                "input_matrix_future_shape": getattr(self.input_matrix_future.value, "shape", None),
                "output_matrix_past_shape": getattr(self.output_matrix_past.value, "shape", None),
                "output_matrix_future_shape": getattr(self.output_matrix_future.value, "shape", None),
            })
        except Exception:
            self.logger.exception("Failed to assign DPC parameter matrix values")
            raise

        self.dpc_problem = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.logger.debug("DPC optimization problem created", extra={"problem_is_dcp": self.dpc_problem.is_dcp() if hasattr(self.dpc_problem, "is_dcp") else None})

    def solve_dpc_problem(self, reference_trajectory, initial_inputs, initial_outputs, sim_step: Optional[int] = None, sim_time: Optional[float] = None):
        """
        Solve the DPC problem. Optionally accepts sim_step and sim_time for logging.
        Captures CVXPY stdout/stderr (compilation and solver iterations) and logs them at DEBUG level.
        """
        ctrl = self.config.controller

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)

        DPC_plan_log = {} #creating a empty variable for logging data
        self.reference_trajectory.value = reference_trajectory
        self.initial_inputs.value = initial_inputs
        self.initial_outputs.value = initial_outputs

        solveability = self.assess_solveability()
        self.logger.debug(
            "Solving DPC problem (prepare inputs/params)",
            extra=deepcopy(solveability),
        )
        DPC_plan_log['solveability'] = solveability

        if ctrl.sampling == "contextual":
            selected_indices = contextual_sampling(
                self.full_output_matrix_past,
                self.full_output_matrix_future,
                np.matrix.flatten(self.initial_outputs.value, order="F"),
                np.matrix.flatten(self.reference_trajectory.value, order="F"),
                self.selected_trajectory_count,
                self.weights.q_k,
                ctrl.debug,
            )
            self.logger.debug("Contextual sampling selected", extra={"count": len(selected_indices)})

            if ctrl.persistently_exciting:
                self.input_matrix_past.value = np.hstack([self.base_input_matrix_past, self.full_input_matrix_past[:, selected_indices]])
                self.input_matrix_future.value = np.hstack([self.base_input_matrix_future, self.full_input_matrix_future[:, selected_indices]])
                self.output_matrix_past.value = np.hstack([self.base_output_matrix_past, self.full_output_matrix_past[:, selected_indices]])
                self.output_matrix_future.value = np.hstack([self.base_output_matrix_future, self.full_output_matrix_future[:, selected_indices]])
            else:
                self.input_matrix_past.value = self.full_input_matrix_past[:, selected_indices]
                self.input_matrix_future.value = self.full_input_matrix_future[:, selected_indices]
                self.output_matrix_past.value = self.full_output_matrix_past[:, selected_indices]
                self.output_matrix_future.value = self.full_output_matrix_future[:, selected_indices]

            DPC_plan_log['contextual_sampling solveability'] = self.assess_solveability()


        # Capture CVXPY textual output (compilation/solver) by redirecting stdout/stderr
        captured = io.StringIO()
        start_time = time.time()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                # pass verbose flag to let CVXPY print detailed messages; capture them.
                self.dpc_problem.solve(solver=cvxpy.OSQP, verbose=self.config.controller.debug, warm_start=True, ignore_dpp=True)
            elapsed = time.time() - start_time
            cvx_text = captured.getvalue()
            # Log captured CVXPY output at DEBUG, include simulation metadata
            self.logger.debug("Captured CVXPY output", extra={"cvxpy_output": cvx_text, "sim_step": sim_step, "sim_time": sim_time, "elapsed_s": elapsed, "cvxpy_status": getattr(self.dpc_problem, "status", None)})
            DPC_plan_log['dpc_problem_solve_time'] = elapsed
        except Exception:
            # If solver raises, capture whatever was written before the exception and log it
            cvx_text = captured.getvalue()
            self.logger.exception("Exception during DPC solver invocation; captured CVXPY output: %s", cvx_text)
            DPC_plan_log['solution'] = 'exception'
            raise

        if self.dpc_problem.status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
            future_ouputs = self.future_ouputs.value
            future_inputs = self.future_inputs.value
            trajectory_weights = self.trajectory_weights.value
            output_matrix_past = self.output_matrix_past.value
            output_matrix_future = self.output_matrix_future.value
            DPC_plan_log['solution'] = 'optimal'
            self.logger.debug("DPC solver returned optimal result", extra={"status": self.dpc_problem.status, "sim_step": sim_step, "sim_time": sim_time})
        else:
            self.logger.warning("DPC solver status not optimal", extra={"status": self.dpc_problem.status, "sim_step": sim_step, "sim_time": sim_time})
            DPC_plan_log['solution'] = 'non-optimal'
            try:
                # Retry once with verbose output (capture again)
                retry_cap = io.StringIO()
                with contextlib.redirect_stdout(retry_cap), contextlib.redirect_stderr(retry_cap):
                    self.dpc_problem.solve(solver=cvxpy.OSQP, verbose=True, warm_start=True)
                retry_text = retry_cap.getvalue()
                future_ouputs = self.future_ouputs.value
                future_inputs = self.future_inputs.value
                trajectory_weights = self.trajectory_weights.value
                output_matrix_past = self.output_matrix_past.value
                output_matrix_future = self.output_matrix_future.value
                self.logger.info("DPC retry completed", extra={"status": self.dpc_problem.status, "retry_output": retry_text, "sim_step": sim_step, "sim_time": sim_time})
            except Exception:
                #Todo create a tracking value for succesfol path planning and a usefull fallback solution as none destabalizes the system
                self.logger.exception("DPC retry failed - returning None as fallback")
                future_inputs, future_ouputs = None, None
                trajectory_weights = None
                output_matrix_past = None
                output_matrix_future = None

        self.data_logger.stats_log(DPC_plan_log) #saving custom data_logger data
        return (
            future_inputs,
            future_ouputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
        )

    def default_constraint_callback(self, past_inputs, past_outputs, future_inputs, future_ouputs):
        constraints = []
        return constraints


    ###------------------------------------------------------------------------------------------------------------
    ### DEBUG Help functions
    ###-------------------------------------------------------------------------------------------------------------
    def assess_solveability(self):
        """Assess DPC problem solve-ability, returning diagnostics for debugging.
        Expensive checks (SVD, scaling, redundancy) only run if self.debug is True.
        """
        result = {
            # NaN/Inf
            "input_matrix_past_nan": False,
            "output_matrix_past_nan": False,
            # Rank and condition
            "input_matrix_past_rank": None,
            "output_matrix_past_rank": None,
            "input_matrix_past_cond": None,
            "output_matrix_past_cond": None,
            # SVD singular values (debug only)
            "input_matrix_past_min_singular": None,
            "input_matrix_past_max_singular": None,
            "input_matrix_past_singular_ratio": None,
            "input_matrix_past_near_rank_deficient": None,
            "output_matrix_past_min_singular": None,
            "output_matrix_past_max_singular": None,
            "output_matrix_past_singular_ratio": None,
            "output_matrix_past_near_rank_deficient": None,
            # Scaling (debug only)
            "input_matrix_past_scaling_ratio": None,
            "input_matrix_past_scaling_issue": None,
            "output_matrix_past_scaling_ratio": None,
            "output_matrix_past_scaling_issue": None,
            # Shape compatibility
            "shape_mismatch": False,
            # DCP compliance
            "problem_is_dcp": None,
            # Constraint redundancy (debug only)
            "constraint_rank": None,
            "constraint_redundant": None,
            "error": None,
        }

        try:
            # --- NaN/Inf checks ---
            result["input_matrix_past_nan"] = np.any(np.isnan(self.input_matrix_past.value)) or np.any(
                np.isinf(self.input_matrix_past.value))
            result["output_matrix_past_nan"] = np.any(np.isnan(self.output_matrix_past.value)) or np.any(
                np.isinf(self.output_matrix_past.value))

            # --- Rank and condition number (always run) ---
            result["input_matrix_past_rank"] = np.linalg.matrix_rank(self.input_matrix_past.value)
            result["output_matrix_past_rank"] = np.linalg.matrix_rank(self.output_matrix_past.value)
            result["input_matrix_past_cond"] = np.linalg.cond(self.input_matrix_past.value)
            result["output_matrix_past_cond"] = np.linalg.cond(self.output_matrix_past.value)

            # --- SVD singular values for near rank-deficiency (debug only) ---
            if self.debug:
                def svd_stats(matrix, tol=1e-8):
                    s = np.linalg.svd(matrix, compute_uv=False)
                    min_sv = np.min(s)
                    max_sv = np.max(s)
                    ratio = min_sv / max_sv if max_sv > 0 else 0
                    return min_sv, max_sv, ratio, ratio < tol

                inp_min_sv, inp_max_sv, inp_ratio, inp_near_rd = svd_stats(self.input_matrix_past.value)
                out_min_sv, out_max_sv, out_ratio, out_near_rd = svd_stats(self.output_matrix_past.value)
                result["input_matrix_past_min_singular"] = inp_min_sv
                result["input_matrix_past_max_singular"] = inp_max_sv
                result["input_matrix_past_singular_ratio"] = inp_ratio
                result["input_matrix_past_near_rank_deficient"] = inp_near_rd
                result["output_matrix_past_min_singular"] = out_min_sv
                result["output_matrix_past_max_singular"] = out_max_sv
                result["output_matrix_past_singular_ratio"] = out_ratio
                result["output_matrix_past_near_rank_deficient"] = out_near_rd

                # --- Scaling issues (debug only) ---
                def scaling_stats(matrix):
                    abs_entries = np.abs(matrix.flatten())
                    if len(abs_entries) == 0:
                        return None, None
                    min_entry = np.min(abs_entries)
                    max_entry = np.max(abs_entries)
                    ratio = max_entry / min_entry if min_entry > 0 else np.inf
                    scaling_issue = ratio > 1e6
                    return ratio, scaling_issue

                inp_scaling_ratio, inp_scaling_issue = scaling_stats(self.input_matrix_past.value)
                out_scaling_ratio, out_scaling_issue = scaling_stats(self.output_matrix_past.value)
                result["input_matrix_past_scaling_ratio"] = inp_scaling_ratio
                result["input_matrix_past_scaling_issue"] = inp_scaling_issue
                result["output_matrix_past_scaling_ratio"] = out_scaling_ratio
                result["output_matrix_past_scaling_issue"] = out_scaling_issue

                # --- Constraint redundancy check (debug only, if self.constraint_matrix exists) ---
                if hasattr(self, "constraint_matrix") and self.constraint_matrix is not None:
                    rank = np.linalg.matrix_rank(self.constraint_matrix)
                    num_constraints = self.constraint_matrix.shape[0]
                    result["constraint_rank"] = rank
                    result["constraint_redundant"] = rank < num_constraints

            # --- Shape compatibility (always run) ---
            if self.input_matrix_past.value.shape[1] != self.trajectory_weights.shape[0]:
                result["shape_mismatch"] = True

            # --- DCP compliance (always run) ---
            result["problem_is_dcp"] = self.dpc_problem.is_dcp() if hasattr(self.dpc_problem, "is_dcp") else None

        except Exception as ex:
            result["error"] = str(ex)

        return result