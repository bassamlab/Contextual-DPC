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

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple
import time
import io
import contextlib
from copy import deepcopy

import cvxpy
import numpy as np
from scipy.sparse import block_diag

# Debug imports
import logging

from dataset.trajectory_dataset import TrajectoryDataset

topic = 'predictive controller'

@dataclass
class PredictiveControllerWeights:
    q_k: np.ndarray
    q_fk: np.ndarray
    r_k: np.ndarray
    r_dk: np.ndarray

# Narrow type for the constraint callback
ConstraintCallback = Callable[
    [
        cvxpy.Variable,   # future_inputs
        cvxpy.Variable,   # future_outputs
    ],
    List[cvxpy.constraints.constraint.Constraint]
]


class PredictiveController:
    def __init__(
            self,
            data: TrajectoryDataset,
            config: Any,
            output_dim: int,
            weights: PredictiveControllerWeights,
            constraint_callback: Optional[ConstraintCallback] = None,
            data_logger: Optional[logging.Logger] = None
    ):
        # Basic injection
        self.log = logging.getLogger(topic)
        self.data_logger = data_logger

        # Loading configurations
        self.config = config
        self.output_dim = output_dim
        self.weights = weights
        self.data = data
        self.log.debug("Initializing DPC instance", extra={"output_dim": output_dim})

        # Pre-declare attributes to avoid "attribute-defined-outside-__init__" warnings
        # Optimization variables (cvxpy.Variable) and parameters (cvxpy.Parameter)
        self.future_inputs = None
        self.future_outputs = None  # kept original spelling to avoid breaking callers

        self.reference_trajectory = None

        # bookkeeping and solver
        self.dpc_problem = None
        self.base_indices = None
        self.constraint_callback = None
        self.constraint_matrix = None

        # initialize from provided data
        # Divide into past/future matrices
        ctrl = self.config.controller

        if constraint_callback is not None:
            self.constraint_callback = constraint_callback
        else:
            self.constraint_callback = self.default_constraint_callback

        # loading variables
        self.base_indices = None

        # initializing DPC problem
        self.log.info("Calling initialize_dpc_problem()")
        self.initialize_dpc_problem()
        self.log.info("initialize_dpc_problem() completed successfully")

    def _init_variables(self):
        ctrl = self.config.controller

        self.future_inputs = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))
        self.future_outputs = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))

        self.reference_trajectory = cvxpy.Parameter((self.output_dim, ctrl.prediction_horizon))
        self.reference_trajectory.value = np.zeros((self.output_dim, ctrl.prediction_horizon))

    def _build_objective(self, objective):
        ctrl = self.config.controller

        # setup weights
        R_block = block_diag(tuple([self.weights.r_k] * ctrl.prediction_horizon))
        Rd_block = block_diag(tuple([self.weights.r_dk] * (ctrl.prediction_horizon - 1)))

        Q_block = [self.weights.q_k] * (ctrl.prediction_horizon - 1)
        Q_block.append(self.weights.q_fk)
        Q_block = block_diag(tuple(Q_block))

        # setting objective
        objective += cvxpy.quad_form(cvxpy.vec(self.future_inputs), R_block)
        objective += cvxpy.quad_form(cvxpy.vec(self.future_outputs) - cvxpy.vec(self.reference_trajectory), Q_block)
        objective += cvxpy.quad_form(cvxpy.vec(cvxpy.diff(self.future_inputs, axis=1)), Rd_block)

        return objective

    def _build_model(self, constraints):
        return constraints

    def _update_variables(self, *args, **kwargs):
        pass

    def initialize_dpc_problem(self):
        ctrl = self.config.controller

        self.log.debug(
            "Initializing DPC cvxpy problem parameters",
            extra={
                "initialization_horizon": ctrl.initialization_horizon,
                "prediction_horizon": ctrl.prediction_horizon,
                "num_inputs": ctrl.num_inputs,
                "num_traj": ctrl.num_traj,
            }
        )
        self._init_variables()

        # setting objective
        objective = 0.0 # Objective value of the optimization problem, set to zero
        objective = self._build_objective(objective)

        # setting constraints
        constraints = []  # Create constraints array
        constraints = self._build_model(constraints)

        # testing constraints via callback
        try:
            ccb = self.constraint_callback(self.future_inputs,
                                           self.future_outputs)
            constraints += ccb
            self.log.debug("Applied constraint callback", extra={"callback_constraints_count": len(ccb)})
        except Exception:
            self.log.warning("Constraint callback raised an exception")
            raise

        self.log.debug("Parameter matrices assigned values", extra={
            "input_matrix_past_shape": getattr(self.input_matrix_past.value, "shape", None),
            "input_matrix_future_shape": getattr(self.input_matrix_future.value, "shape", None),
            "output_matrix_past_shape": getattr(self.output_matrix_past.value, "shape", None),
            "output_matrix_future_shape": getattr(self.output_matrix_future.value, "shape", None),
        })

        self.dpc_problem = cvxpy.Problem(cvxpy.Minimize(objective), constraints)
        self.log.debug("DPC optimization problem created", extra={
            "problem_is_dcp": self.dpc_problem.is_dcp() if hasattr(self.dpc_problem, "is_dcp") else None},
            )

    def _extract_solution(self):
        """Read solution-related cvxpy Parameters/Variables once."""
        return (
            getattr(self.future_inputs, "value", None),
            getattr(self.future_outputs, "value", None),
        )

    def _solve_with_capture(self, solver_kwargs: Optional[dict] = None) -> dict:
        """
        Run the CVXPY solve while capturing stdout/stderr.

        Returns a dict:
          {
            "status": "ok" | "exception",
            "exception": Exception or None,
            "cvx_text": str,
            "elapsed": float
          }
        """
        solver_kwargs = solver_kwargs or {}
        captured = io.StringIO()
        start_time = time.time()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                # keep consistent solver selection; allow caller to change verbosity/warm_start
                self.dpc_problem.solve(solver=cvxpy.OSQP, verbose=self.config.controller.debug_LQR, **solver_kwargs)
            elapsed = time.time() - start_time
            return {"status": "ok", "exception": None, "cvx_text": captured.getvalue(), "elapsed": elapsed}
        except Exception as exc:
            elapsed = time.time() - start_time
            return {"status": "exception", "exception": exc, "cvx_text": captured.getvalue(), "elapsed": elapsed}

    def solve(self, *args, **kwargs) -> Tuple[
        Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        pass

    def default_constraint_callback(self, future_inputs, future_outputs):
        constraints = []
        return constraints

    # ------------------------------------------------------------------------------------------------------------
    # DEBUG Help functions
    # -------------------------------------------------------------------------------------------------------------
    def diagnostic_assessment(self):
        """Assess DPC problem-solve-ability, returning diagnostics for debugging.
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
#            result["input_matrix_past_rank"] = np.linalg.matrix_rank(self.input_matrix_past.value)
#            result["output_matrix_past_rank"] = np.linalg.matrix_rank(self.output_matrix_past.value)
#            result["input_matrix_past_cond"] = np.linalg.cond(self.input_matrix_past.value)
#            result["output_matrix_past_cond"] = np.linalg.cond(self.output_matrix_past.value)

            # --- SVD singular values for near rank-deficiency (debug only) ---
            if self.config.controller.debug_matrix_rank:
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
