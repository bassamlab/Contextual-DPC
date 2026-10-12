import logging
from copy import deepcopy
from dataclasses import dataclass

import cvxpy
import numpy as np
import time

from controller.base.predictive_controller import PredictiveController  # adjust import path as needed

topic = 'dpc'

@dataclass
class DPCInitialCondition:
    initial_inputs: np.ndarray
    initial_outputs: np.ndarray

class DPC(PredictiveController):
    def __init__(self, *args, **kwargs):
        self.log = logging.getLogger(topic)  # override logger name before super().__init__
        super().__init__(*args, **kwargs)

    def solve(self, reference_trajectory, initial_condition, sim_step=None, sim_time=None):
        """
                Solve the DPC problem with clearer, non-redundant handling of solver calls.

                Behavior:
                  - Set parameters & optionally perform offline sampling (unchanged).
                  - Run a single solve with verbosity controlled by config.controller.debug.
                  - If the solve raised an exception, re-raise after logging captured text.
                  - If the solve completed but status is non-optimal, return fallback Nones (no retry).
                """
        ctrl = self.config.controller
        DPC_plan_log = {}  # logging dictionary

        # Ensure the cvxpy Parameter objects are present
        # if self.reference_trajectory is None or self.initial_inputs is None or self.initial_outputs is None:
        #    raise RuntimeError("DPC was not initialized correctly; cvxpy parameters are missing.")

        # Assign Parameter values

        self._update_variables(reference_trajectory, initial_condition)

        # ref_distance = np.linalg.norm(reference_trajectory[:,0] - initial_outputs[:, -1])
        # expected_distance = np.linalg.norm(initial_outputs[:, -2] - initial_outputs[:, -1])
        # alpha = 1/expected_distance if expected_distance > 1e-1 else 10.0
        # scale = 1.0 + alpha * ref_distance
        # self.lambda_g_param.value = ctrl.lambda_g * scale
        # self.lambda_sigma_param.value = ctrl.lambda_sigma * scale

        # Single solve (captures stdout/stderr); verbosity controlled by config
        primary_result = self._solve_with_capture(
            solver_kwargs={
                # Start OSQP from the previous step's solution (cvxpy's solve() defaults to False).
                "warm_start": True,
                # e.g. controller.solver_options={eps_abs: 1e-4, eps_rel: 1e-4, polish: false}
                **self.config.controller.get("solver_options", {}),
                #"solver": "CPLEX",
                #"warm_start": False,
                #"ignore_dpp": True,
                #"eps_abs": 1e-6,
                #"eps_rel": 1e-6,
                #"max_iter": 10000,
                #"polish": True,
                #"check_termination": 25,
                #"adaptive_rho": True,
            }
        )

        # Log captured text and time for primary attempt
        self.log.debug("Captured CVXPY output (primary solve)",
                       extra={"cvxpy_output": primary_result["cvx_text"],
                              "sim_step": sim_step, "sim_time": sim_time,
                              "elapsed_s": primary_result["elapsed"],
                              "cvxpy_status": getattr(self.problem, "status", None)})
        DPC_plan_log['[DPC]_problem_solve_time'] = primary_result["elapsed"]

        if primary_result["status"] == "exception":
            # If the solver crashed, log the captured text and re-raise the underlying exception.
            self.log.warning("Exception during DPC solver invocation; captured CVXPY output: %s",
                             primary_result["cvx_text"])
            DPC_plan_log['[DPC]_solution_type'] = 'exception'
            # Re-raise to preserve behavior of the original code
            raise primary_result["exception"]

        # Strict success criterion: only OPTIMAL is accepted.
        status = getattr(self.problem, "status", None)
        if status == cvxpy.OPTIMAL or status == cvxpy.OPTIMAL_INACCURATE:
            # Successful/usable solution
            future_inputs, future_outputs, trajectory_weights, output_matrix_past, output_matrix_future = self._extract_solution()
            DPC_plan_log['[DPC]_solution_type'] = 'optimal'
            self.log.debug("DPC solver returned optimal result",
                           extra={"status": self.problem.status, "sim_step": sim_step, "sim_time": sim_time})
        else:
            DPC_plan_log['[DPC]_solution_type'] = 'non-optimal'
            msg = (
                f"DPC solver did not return OPTIMAL (status={status}). "
                f"sim_step={sim_step}, sim_time={sim_time}"
            )
            self.log.error(msg, extra={"status": status, "sim_step": sim_step, "sim_time": sim_time})
            raise RuntimeError(msg)

        self.data_logger.log_dpc_step(
            t=sim_time if sim_time is not None else time.time(),
            initial_inputs=deepcopy(self.initial_inputs.value),
            initial_outputs=deepcopy(self.initial_outputs.value),
            reference_trajectory=deepcopy(self.reference_trajectory.value),
            future_inputs=deepcopy(self.future_inputs.value),
            future_outputs=deepcopy(self.future_outputs.value),
            trajectory_weights=deepcopy(self.trajectory_weights.value),
            input_matrix_past=deepcopy(self.input_matrix_past.value),
            input_matrix_future=deepcopy(self.input_matrix_future.value),
            output_matrix_past=deepcopy(self.output_matrix_past.value),
            output_matrix_future=deepcopy(self.output_matrix_future.value),
            input_slack_past=deepcopy(self.input_slack_past.value),
            input_slack_future=deepcopy(self.input_slack_future.value),
            output_slack_past=deepcopy(self.output_slack_past.value),
            output_slack_future=deepcopy(self.output_slack_future.value),
            dataset_labels=deepcopy(self.model.dataset_labels[self.meta["selected_indices"]]),
            # evidence-weighted sampling only: posterior weight and fit residual per dataset label
            **({"evidence_labels": np.asarray(self.meta["evidence_labels"]),
                "evidence_weights": np.asarray(self.meta["evidence_weights"]),
                "evidence_residuals": np.asarray(self.meta["evidence_residuals"])}
               if "evidence_weights" in self.meta else {}),
        )
        selected_labels = self.model.dataset_labels[self.meta["selected_indices"]]
        selected_weights = self.trajectory_weights.value

        unique_labels = np.unique(selected_labels)

        # usage = np.array([
        #     np.sum(np.abs(selected_weights[selected_labels == lab]))
        #     for lab in unique_labels
        # ])
        # usage_fraction = usage / usage.sum()

        usage = np.array([
            sum(
                np.linalg.norm(matrix[:, selected_labels == lab] @ selected_weights[selected_labels == lab]) ** 2
                for matrix in [self.output_matrix_past.value, self.output_matrix_future.value]
            )
            for lab in unique_labels
        ])
        usage_fraction = usage / usage.sum()

        counts = np.array([
            np.sum(selected_labels == lab)
            for lab in unique_labels
        ])
        data_fraction = counts / counts.sum()

        meta = {"usage_fraction": usage_fraction, "data_fraction": data_fraction, "unique_labels": unique_labels}
        if "evidence_weights" in self.meta:  # evidence-weighted sampling: the sampler's posterior over the datasets
            meta["evidence_labels"] = np.asarray(self.meta["evidence_labels"])
            meta["evidence_weights"] = np.asarray(self.meta["evidence_weights"])

        # for lab, df, uf in zip(unique_labels, data_fraction, usage_fraction):
        #     print(f"dataset {lab}: data_fraction={df:.4%}, usage_fraction={uf:.4%}")
        # print(f"dataset {unique_labels[0]}: data_fraction={data_fraction[0]:.4%}, usage_fraction={usage_fraction[0]:.4%}")

        return (
            future_inputs,
            future_outputs,
            trajectory_weights,
            output_matrix_past,
            output_matrix_future,
            meta,
        )

    def _init_variables(self):
        super()._init_variables()

        ctrl = self.config.controller

        # weights
        self.trajectory_weights = cvxpy.Variable(ctrl.num_traj)

        # slack variables
        self.output_slack_past = cvxpy.Variable((self.output_dim, ctrl.initialization_horizon))
        self.input_slack_past = cvxpy.Variable((ctrl.num_inputs, ctrl.initialization_horizon))
        self.output_slack_future = cvxpy.Variable((self.output_dim, ctrl.prediction_horizon))
        self.input_slack_future = cvxpy.Variable((ctrl.num_inputs, ctrl.prediction_horizon))

        # DeePC Initialize contextual matrices
        self.input_matrix_past = cvxpy.Parameter((ctrl.initialization_horizon * ctrl.num_inputs, ctrl.num_traj))
        self.input_matrix_past.value = np.zeros((ctrl.initialization_horizon * ctrl.num_inputs, ctrl.num_traj))

        self.output_matrix_past = cvxpy.Parameter((ctrl.initialization_horizon * self.output_dim, ctrl.num_traj))
        self.output_matrix_past.value = np.zeros((ctrl.initialization_horizon * self.output_dim, ctrl.num_traj))

        self.input_matrix_future = cvxpy.Parameter((ctrl.prediction_horizon * ctrl.num_inputs, ctrl.num_traj))
        self.input_matrix_future.value = np.zeros((ctrl.prediction_horizon * ctrl.num_inputs, ctrl.num_traj))

        self.output_matrix_future = cvxpy.Parameter((ctrl.prediction_horizon * self.output_dim, ctrl.num_traj))
        self.output_matrix_future.value = np.zeros((ctrl.prediction_horizon * self.output_dim, ctrl.num_traj))

        self.initial_inputs = cvxpy.Parameter((ctrl.num_inputs, ctrl.initialization_horizon))
        self.initial_inputs.value = np.zeros((ctrl.num_inputs, ctrl.initialization_horizon))

        self.initial_outputs = cvxpy.Parameter((self.output_dim, ctrl.initialization_horizon))
        self.initial_outputs.value = np.zeros((self.output_dim, ctrl.initialization_horizon))

        # slack weights
        self.lambda_g_param = cvxpy.Parameter(nonneg=True)
        self.lambda_g_param.value = ctrl.lambda_g
        self.lambda_sigma_param = cvxpy.Parameter(nonneg=True)
        self.lambda_sigma_param.value = ctrl.lambda_sigma

    def _build_objective(self, objective):
        objective = super()._build_objective(objective)
        ctrl = self.config.controller
        trajectory_weight_penalty = self.lambda_g_param
        output_slack_penalty = self.lambda_sigma_param
        # Optional separate penalty for the past-input slack (controller.lambda_sigma_u); defaults to lambda_sigma.
        input_slack_penalty = ctrl.get("lambda_sigma_u", None) or self.lambda_sigma_param

        objective += (
                trajectory_weight_penalty
                # = quad_form(g, I); sum_squares avoids cvxpy's ARPACK PSD check, which fails for some num_traj
                * cvxpy.sum_squares(self.trajectory_weights)
                * ctrl.num_traj
        )
        objective += ctrl.num_traj * output_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.output_slack_past),
            np.diag(np.ones(self.output_dim * ctrl.initialization_horizon)),
        )
        # Optional relative weight per input (controller.input_slack_weights, e.g. [throttle, steering]); default all 1.
        # cvxpy.vec stacks column-wise: [u1(0), u2(0), u1(1), ...], so the weights repeat per time step.
        input_slack_weights = np.asarray(ctrl.get("input_slack_weights", None) or np.ones(ctrl.num_inputs), dtype=float)
        objective += ctrl.num_traj * input_slack_penalty * cvxpy.quad_form(
            cvxpy.vec(self.input_slack_past), np.diag(np.tile(input_slack_weights, ctrl.initialization_horizon))
        )
        # Penalize change from last initial input to first future input
        last_initial_input = self.initial_inputs[:, -1]
        first_future_input = self.future_inputs[:, 0]
        objective += ctrl.num_traj * cvxpy.quad_form(
            first_future_input - last_initial_input,
            self.weights.r_dk
        )
        #objective += ctrl.num_traj * output_slack_penalty * cvxpy.quad_form(
        #    cvxpy.vec(self.output_slack_future),
        #    np.diag(np.ones(self.output_dim * ctrl.prediction_horizon)),
        #)
        #objective += ctrl.num_traj * input_slack_penalty * cvxpy.quad_form(
        #    cvxpy.vec(self.input_slack_future), np.diag(np.ones(ctrl.num_inputs * ctrl.prediction_horizon))
        #

        return objective

    def _build_model(self, constraints):
        constraints = super()._build_model(constraints)

        ctrl = self.config.controller

        constraints += [
            # controller.input_slack (default false = paper formulation, U_p g = u_ini) relaxes the past-input
            # consistency with the penalized slack sigma_u, as the lab controller needs at 50 Hz.
            self.input_matrix_past @ self.trajectory_weights == cvxpy.vec(self.initial_inputs)
            + (cvxpy.vec(self.input_slack_past) if ctrl.get("input_slack", False) else 0),
            self.output_matrix_past @ self.trajectory_weights == cvxpy.vec(self.initial_outputs) + cvxpy.vec(self.output_slack_past),
            self.input_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_inputs), #+ cvxpy.vec(self.input_slack_future),
            self.output_matrix_future @ self.trajectory_weights == cvxpy.vec(self.future_outputs) #+ cvxpy.vec(self.output_slack_future),
        ]
        constraints += [cvxpy.sum(self.trajectory_weights) == 1]
        #constraints += [self.trajectory_weights >= 0]

        #constraints += [self.output_slack_past[:, -1] == 0]

        # Offline data sampling (if not online)
        if not ctrl.path_sampling.online_sampling:
            [
                self.input_matrix_past.value, self.input_matrix_future.value,
                self.output_matrix_past.value, self.output_matrix_future.value,
                meta
            ] = self.model.select_trajectories(self.config)

        return constraints

    def _update_variables(self, reference_trajectory, initial_condition):
        super()._update_variables(reference_trajectory, initial_condition)

        ctrl = self.config.controller

        # Converting inputs
        initial_inputs = np.array(initial_condition.initial_inputs)
        initial_outputs = np.array(initial_condition.initial_outputs)

        self.initial_inputs.value = initial_inputs
        self.initial_outputs.value = initial_outputs

        # Offline data sampling if enabled
        if ctrl.path_sampling.online_sampling:
            [
                self.input_matrix_past.value, self.input_matrix_future.value,
                self.output_matrix_past.value, self.output_matrix_future.value,
                self.meta
            ] = self.model.select_trajectories(
                self.config,
                initial_inputs=np.matrix.flatten(self.initial_inputs.value, order="F"),
                initial_outputs=np.matrix.flatten(self.initial_outputs.value, order="F"),
                reference_future=np.matrix.flatten(self.reference_trajectory.value, order="F"),
            )


    def _extract_solution(self):
        """Read solution-related cvxpy Parameters/Variables once."""
        return (
            getattr(self.future_inputs, "value", None),
            getattr(self.future_outputs, "value", None),
            getattr(self.trajectory_weights, "value", None),
            getattr(self.output_matrix_past, "value", None),
            getattr(self.output_matrix_future, "value", None),
        )