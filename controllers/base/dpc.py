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

from controllers.DataSampling import sampler_selection


@dataclass
class DPCdata:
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
        # Basic injection
        self.logger = logger or logging.getLogger(__name__)
        self.data_logger = data_logger
        # Guard the optional data_logger (do not assume it's provided)
        if self.data_logger is not None and hasattr(self.data_logger, "add_tracked_stats"):
            self.data_logger.add_tracked_stats(['[DPC] solution type', '[DPC] Problem solve time',
                                                '[DPC] Online sampling solve-ability', '[DPC] solve-ability'])
        self.debug = debug
        self.config = config
        self.output_dim = output_dim
        self.weights = weights
        self.data = data
        self.logger.debug("Initializing DPC instance", extra={"output_dim": output_dim})

        # Pre-declare attributes to avoid "attribute-defined-outside-__init__" warnings
        # Optimization variables (cvxpy.Variable) and parameters (cvxpy.Parameter)
        self.future_inputs = None
        self.future_outputs = None  # kept original spelling to avoid breaking callers
        self.trajectory_weights = None
        self.output_slack_past = None
        self.input_slack_past = None
        self.output_slack_future = None
        self.input_slack_future = None

        self.input_matrix_past = None
        self.input_matrix_future = None
        self.output_matrix_past = None
        self.output_matrix_future = None
        self.initial_inputs = None
        self.initial_outputs = None
        self.reference_trajectory = None

        # matrices derived from data (base selection)
        self.base_input_matrix_past = None
        self.base_input_matrix_future = None
        self.base_output_matrix_past = None
        self.base_output_matrix_future = None

        # full matrices (sliced later)
        self.full_input_matrix_past = None
        self.full_input_matrix_future = None
        self.full_output_matrix_past = None
        self.full_output_matrix_future = None

        # bookkeeping and solver
        self.dpc_problem = None
        self.base_indices = None
        self.selected_trajectory_count = None
        self.constraint_callback = None
        self.constraint_matrix = None

        # initialize from provided data
        # Divide into past/future matrices
        ctrl = self.config.controller
        self.full_input_matrix_past = self.data.input_matrix[: ctrl.initialization_horizon * ctrl.num_inputs]
        self.full_input_matrix_future = self.data.input_matrix[ctrl.initialization_horizon * ctrl.num_inputs:]
        self.full_output_matrix_past = self.data.output_matrix[: ctrl.initialization_horizon * self.output_dim]
        self.full_output_matrix_future = self.data.output_matrix[ctrl.initialization_horizon * self.output_dim:]

        if constraint_callback is not None:
            self.constraint_callback = constraint_callback
        else:
            self.constraint_callback = self.default_constraint_callback

        self.logger.debug("Calling initialize_dpc_problem()")
        self.initialize_dpc_problem()
        self.logger.debug("initialize_dpc_problem() completed successfully")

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

        # Variables and parameters
        self.future_inputs = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))
        self.future_outputs = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))
        self.trajectory_weights = cvxpy.Variable(ctrl.num_traj)
        self.output_slack_past = cvxpy.Variable((self.output_dim, ctrl.initialization_horizon))
        self.input_slack_past = cvxpy.Variable((ctrl.num_inputs, ctrl.initialization_horizon))
        self.output_slack_future = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))
        self.input_slack_future = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))

        objective = 0.0
        constraints = []

        # Set up input and output matrices as cvxpy Parameters and initialize .value
        self.output_matrix_past = cvxpy.Parameter((ctrl.initialization_horizon * self.output_dim, ctrl.num_traj))
        self.output_matrix_past.value = np.zeros((ctrl.initialization_horizon * self.output_dim, ctrl.num_traj))

        self.output_matrix_future = cvxpy.Parameter((ctrl.prediction_horizon * self.output_dim, ctrl.num_traj))
        self.output_matrix_future.value = np.zeros((ctrl.prediction_horizon * self.output_dim, ctrl.num_traj))

        self.initial_inputs = cvxpy.Parameter((ctrl.num_inputs, ctrl.initialization_horizon))
        self.initial_inputs.value = np.zeros((ctrl.num_inputs, ctrl.initialization_horizon))

        self.initial_outputs = cvxpy.Parameter((self.output_dim, ctrl.initialization_horizon))
        self.initial_outputs.value = np.zeros((self.output_dim, ctrl.initialization_horizon))

        self.reference_trajectory = cvxpy.Parameter((self.output_dim, ctrl.prediction_horizon))
        self.reference_trajectory.value = np.zeros((self.output_dim, ctrl.prediction_horizon))

        # setup weights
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

        trajectory_weight_penalty = ctrl.lambda_g
        output_slack_penalty = ctrl.lambda_sigma
        input_slack_penalty = ctrl.lambda_sigma

        # setting objective
        objective += cvxpy.quad_form(cvxpy.vec(self.future_inputs), R_block)
        objective += cvxpy.quad_form(cvxpy.vec(self.future_outputs) - cvxpy.vec(self.reference_trajectory), Q_block)
        objective += cvxpy.quad_form(cvxpy.vec(cvxpy.diff(self.future_inputs, axis=1)), Rd_block)
        objective += (
                trajectory_weight_penalty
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

        # setting constraints
        constraints += [
            self.input_matrix_past @ self.trajectory_weights == cvxpy.vec(self.initial_inputs),
            self.output_matrix_past @ self.trajectory_weights
            == cvxpy.vec(self.initial_outputs) + cvxpy.vec(self.output_slack_past),
            self.input_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_inputs),
            self.output_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_outputs),
        ]
        constraints += [cvxpy.sum(self.trajectory_weights) == 1]

        # testing constraints via callback
        try:
            ccb = self.constraint_callback(self.initial_inputs, self.initial_outputs, self.future_inputs,
                                           self.future_outputs)
            constraints += ccb
            self.logger.debug("Applied constraint callback", extra={"callback_constraints_count": len(ccb)})
        except Exception:
            self.logger.exception("Constraint callback raised an exception")
            raise

        # Setting pre-slicing (persistently exciting)
        if ctrl.persistently_exciting:
            self.make_base_selection()
            self.logger.debug(
                "Applied persistently_exciting slicing",
                extra={"num_selected": len(self.base_indices), "remaining": self.full_input_matrix_past.shape[1]},
            )
        else:
            self.selected_trajectory_count = ctrl.num_traj

        # Offline data sampling (if not online)
        if not ctrl.online_sampling:
            [
                self.input_matrix_past.value, self.input_matrix_future.value,
                self.output_matrix_past.value, self.output_matrix_future.value,
            ] = sampler_selection.select_trajectories(
                self.full_input_matrix_past, self.full_output_matrix_past,
                self.full_input_matrix_future, self.full_output_matrix_future,
                self.config,
                self.base_input_matrix_past, self.base_input_matrix_future,
                self.base_output_matrix_past, self.base_output_matrix_future,
                debug=self.debug
            )

        self.logger.debug("Parameter matrices assigned values", extra={
            "input_matrix_past_shape": getattr(self.input_matrix_past.value, "shape", None),
            "input_matrix_future_shape": getattr(self.input_matrix_future.value, "shape", None),
            "output_matrix_past_shape": getattr(self.output_matrix_past.value, "shape", None),
            "output_matrix_future_shape": getattr(self.output_matrix_future.value, "shape", None),
        })

        self.dpc_problem = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.logger.debug("DPC optimization problem created", extra={
            "problem_is_dcp": self.dpc_problem.is_dcp() if hasattr(self.dpc_problem, "is_dcp") else None})

    # ------------------------------------------------------------------------------------------------------------
    # Initialization dpc problem help functions
    # -------------------------------------------------------------------------------------------------------------
    def make_base_selection(self):
        """
        Perform deterministic base selection (persistently_exciting base set).
        Caller should only call this if ctrl.persistently_exciting is True.
        """
        ctrl = self.config.controller

        # validation
        total_cols = self.full_input_matrix_past.shape[1]
        num_base_traj = (ctrl.initialization_horizon + ctrl.prediction_horizon) * ctrl.num_inputs
        if num_base_traj >= total_cols:
            raise ValueError("num_base_traj >= available trajectories; reduce horizon or num_inputs or increase data.")

        # Stack inputs (input_past and input_future) and compute leverage
        stacked_inputs = np.vstack([self.full_input_matrix_past, self.full_input_matrix_future])
        U, s, Vt = np.linalg.svd(stacked_inputs, full_matrices=False)
        leverage_scores = np.sum(Vt ** 2, axis=0)
        base_indices = np.argsort(leverage_scores)[-num_base_traj:]
        base_indices = np.sort(base_indices).astype(np.int64)

        not_selected_indices = np.setdiff1d(np.arange(total_cols, dtype=np.int64), base_indices, assume_unique=True)

        self.base_input_matrix_past = self.full_input_matrix_past[:, base_indices]
        self.base_input_matrix_future = self.full_input_matrix_future[:, base_indices]
        self.base_output_matrix_past = self.full_output_matrix_past[:, base_indices]
        self.base_output_matrix_future = self.full_output_matrix_future[:, base_indices]

        self.full_input_matrix_past = self.full_input_matrix_past[:, not_selected_indices]
        self.full_input_matrix_future = self.full_input_matrix_future[:, not_selected_indices]
        self.full_output_matrix_past = self.full_output_matrix_past[:, not_selected_indices]
        self.full_output_matrix_future = self.full_output_matrix_future[:, not_selected_indices]

        # update self to remember base matrices if you want (optional)
        self.base_indices = base_indices

        self.selected_trajectory_count = int(ctrl.num_traj - num_base_traj)

    def solve_dpc_problem(self, reference_trajectory, initial_inputs, initial_outputs, sim_step: Optional[int] = None,
                          sim_time: Optional[float] = None):
        """
        Solve the DPC problem. Optionally accepts sim_step and sim_time for logging.
        Captures CVXPY stdout/stderr (compilation and solver iterations) and logs them at DEBUG level.
        """
        ctrl = self.config.controller

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)

        DPC_plan_log = {}  # creating an empty variable for logging data
        # Set cvxpy Parameter values (assume initialize_dpc_problem set them up)
        if self.reference_trajectory is None or self.initial_inputs is None or self.initial_outputs is None:
            raise RuntimeError("DPC was not initialized correctly; cvxpy parameters are missing.")

        self.reference_trajectory.value = reference_trajectory
        self.initial_inputs.value = initial_inputs
        self.initial_outputs.value = initial_outputs

        is_solvable = self.diagnostic_assessment()
        self.logger.debug(
            "Solving DPC problem (prepare inputs/params)",
            extra=deepcopy(is_solvable),
        )
        DPC_plan_log['[DPC] solve-ability'] = is_solvable

        # Offline data sampling if online_sampling is enabled
        if ctrl.online_sampling:
            [
                self.input_matrix_past.value, self.input_matrix_future.value,
                self.output_matrix_past.value, self.output_matrix_future.value,
            ] = sampler_selection.select_trajectories(
                self.full_input_matrix_past, self.full_output_matrix_past,
                self.full_input_matrix_future, self.full_output_matrix_future,
                self.config,
                self.base_input_matrix_past, self.base_input_matrix_future,
                self.base_output_matrix_past, self.base_output_matrix_future,
                debug=self.debug
            )
            DPC_plan_log['[DPC] Online sampling solve-ability'] = self.diagnostic_assessment()

        # Capture CVXPY textual output (compilation/solver) by redirecting stdout/stderr
        captured = io.StringIO()
        start_time = time.time()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                # pass verbose flag to let CVXPY print detailed messages; capture them.
                self.dpc_problem.solve(solver=cvxpy.OSQP, verbose=self.config.controller.debug, warm_start=True,
                                       ignore_dpp=True)
            elapsed = time.time() - start_time
            cvx_text = captured.getvalue()
            # Log captured CVXPY output at DEBUG, include simulation metadata
            self.logger.debug("Captured CVXPY output",
                              extra={"cvxpy_output": cvx_text, "sim_step": sim_step, "sim_time": sim_time,
                                     "elapsed_s": elapsed, "cvxpy_status": getattr(self.dpc_problem, "status", None)})
            DPC_plan_log['[DPC] Problem solve time'] = elapsed
        except Exception:
            # If the solver raises, capture whatever was written before the exception and log it
            cvx_text = captured.getvalue()
            self.logger.exception("Exception during DPC solver invocation; captured CVXPY output: %s", cvx_text)
            DPC_plan_log['[DPC] Solution type'] = 'exception'
            raise

        if self.dpc_problem.status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
            future_outputs = self.future_outputs.value
            future_inputs = self.future_inputs.value
            trajectory_weights = self.trajectory_weights.value
            output_matrix_past = self.output_matrix_past.value
            output_matrix_future = self.output_matrix_future.value
            DPC_plan_log['[DPC] Solution type'] = 'optimal'
            self.logger.debug("DPC solver returned optimal result",
                              extra={"status": self.dpc_problem.status, "sim_step": sim_step, "sim_time": sim_time})
        else:
            self.logger.warning("DPC solver status not optimal",
                                extra={"status": self.dpc_problem.status, "sim_step": sim_step, "sim_time": sim_time})
            DPC_plan_log['[DPC] Solution type'] = 'non-optimal'
            try:
                # Retry once with verbose output (capture again)
                retry_cap = io.StringIO()
                with contextlib.redirect_stdout(retry_cap), contextlib.redirect_stderr(retry_cap):
                    self.dpc_problem.solve(solver=cvxpy.OSQP, verbose=True, warm_start=True)
                retry_text = retry_cap.getvalue()
                future_outputs = self.future_outputs.value
                future_inputs = self.future_inputs.value
                trajectory_weights = self.trajectory_weights.value
                output_matrix_past = self.output_matrix_past.value
                output_matrix_future = self.output_matrix_future.value
                self.logger.info("DPC retry completed",
                                 extra={"status": self.dpc_problem.status, "retry_output": retry_text,
                                        "sim_step": sim_step, "sim_time": sim_time})
            except Exception:
                DPC_plan_log['[DPC] Solution type'] = 'failed'
                self.logger.exception("DPC retry failed - returning None as fallback")
                future_inputs, future_outputs = None, None
                trajectory_weights = None
                output_matrix_past = None
                output_matrix_future = None

        # Guard optional data_logger
        if self.data_logger is not None and hasattr(self.data_logger, "stats_log"):
            self.data_logger.stats_log(DPC_plan_log)  # saving custom data_logger data
        return (
            future_inputs,
            future_outputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
        )

    def default_constraint_callback(self, past_inputs, past_outputs, future_inputs, future_outputs):
        constraints = []
        return constraints

    # ------------------------------------------------------------------------------------------------------------
    # DEBUG Help functions
    # -------------------------------------------------------------------------------------------------------------
    def diagnostic_assessment(self):
        """Assess DPC problem-solve-ability, returning diagnostics for debugging.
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
