from typing import Optional
import numpy as np
from experiment_logging.experiment_log import ExperimentLog


class ExperimentLogger:

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._experiment_buf = None
        self._dpc_buf = None
        self._log = None
        self._context = {}

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_context(self, context: dict) -> None:
        if not hasattr(self, "_context") or self._context is None:
            self._context = {}

        for k, v in context.items():
            if isinstance(v, np.ndarray):
                self._context[k] = v
            else:
                self._context[k] = np.asarray(v) if isinstance(v, (list, tuple)) else v

    def log_experiment_step(
        self,
        *,
        t: float,
        progress: float,
        state: np.ndarray,
        input: np.ndarray,
        reference: Optional[np.ndarray] = None,
        output: Optional[np.ndarray] = None,
    ) -> None:
        if self._experiment_buf is None:
            self._experiment_buf = {
                "time": [],
                "progress": [],
                "state": [],
                "input": [],
                "reference": [],
                "output": [],
            }
        self._experiment_buf["time"].append(t)
        self._experiment_buf["progress"].append(progress)
        self._experiment_buf["state"].append(state)
        self._experiment_buf["input"].append(input)
        self._experiment_buf["reference"].append(reference)
        self._experiment_buf["output"].append(output)

    def log_dpc_step(
        self,
        *,
        t: float,
        initial_inputs: Optional[np.ndarray] = None,
        initial_outputs: Optional[np.ndarray] = None,
        reference_trajectory: Optional[np.ndarray] = None,
        future_inputs: Optional[np.ndarray] = None,
        future_outputs: Optional[np.ndarray] = None,
        trajectory_weights: Optional[np.ndarray] = None,
        input_matrix_past: Optional[np.ndarray] = None,
        input_matrix_future: Optional[np.ndarray] = None,
        output_matrix_past: Optional[np.ndarray] = None,
        output_matrix_future: Optional[np.ndarray] = None,
        input_slack_past: Optional[np.ndarray] = None,
        input_slack_future: Optional[np.ndarray] = None,
        output_slack_past: Optional[np.ndarray] = None,
        output_slack_future: Optional[np.ndarray] = None,
        dataset_labels: Optional[np.ndarray] = None,
        **_extra,  # fields only the lab logger records (e.g. evidence_weights)
    ) -> None:
        if self._dpc_buf is None:
            self._dpc_buf = {
                "time": [],
                "initial_inputs": [],
                "initial_outputs": [],
                "reference_trajectory": [],
                "future_inputs": [],
                "future_outputs": [],
                "trajectory_weights": [],
                "input_matrix_past": [],
                "input_matrix_future": [],
                "output_matrix_past": [],
                "output_matrix_future": [],
                "input_slack_past": [],
                "input_slack_future": [],
                "output_slack_past": [],
                "output_slack_future": [],
                "dataset_labels": [],
            }
        self._dpc_buf["time"].append(t)
        self._dpc_buf["initial_inputs"].append(initial_inputs)
        self._dpc_buf["initial_outputs"].append(initial_outputs)
        self._dpc_buf["reference_trajectory"].append(reference_trajectory)
        self._dpc_buf["future_inputs"].append(future_inputs)
        self._dpc_buf["future_outputs"].append(future_outputs)
        self._dpc_buf["trajectory_weights"].append(trajectory_weights)
        self._dpc_buf["input_matrix_past"].append(input_matrix_past)
        self._dpc_buf["input_matrix_future"].append(input_matrix_future)
        self._dpc_buf["output_matrix_past"].append(output_matrix_past)
        self._dpc_buf["output_matrix_future"].append(output_matrix_future)
        self._dpc_buf["input_slack_past"].append(input_slack_past)
        self._dpc_buf["input_slack_future"].append(input_slack_future)
        self._dpc_buf["output_slack_past"].append(output_slack_past)
        self._dpc_buf["output_slack_future"].append(output_slack_future)
        self._dpc_buf["dataset_labels"].append(dataset_labels)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def has_experiment_steps(self) -> bool:
        return self._experiment_buf is not None

    @property
    def has_dpc_steps(self) -> bool:
        return self._dpc_buf is not None

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    def finalize(self, context: dict) -> ExperimentLog:
        def _opt(arr):
            return None if all(v is None for v in arr) else np.asarray(arr)

        merged_context = {}
        if hasattr(self, "_context") and self._context is not None:
            merged_context.update(self._context)
        if context is not None:
            merged_context.update(context)

        experiment_arrays = None
        if self.has_experiment_steps:
            buf = self._experiment_buf
            experiment_arrays = dict(
                time=np.asarray(buf["time"]),
                progress=np.asarray(buf["progress"]),
                state=np.asarray(buf["state"]),
                input=np.asarray(buf["input"]),
                reference=_opt(buf["reference"]),
                output=_opt(buf["output"]),
            )

        dpc_arrays = None
        if self.has_dpc_steps:
            buf = self._dpc_buf
            dpc_arrays = dict(
                time=np.asarray(buf["time"]),
                initial_inputs=_opt(buf["initial_inputs"]),
                initial_outputs=_opt(buf["initial_outputs"]),
                reference_trajectory=_opt(buf["reference_trajectory"]),
                future_inputs=_opt(buf["future_inputs"]),
                future_outputs=_opt(buf["future_outputs"]),
                trajectory_weights=_opt(buf["trajectory_weights"]),
                input_matrix_past=_opt(buf["input_matrix_past"]),
                input_matrix_future=_opt(buf["input_matrix_future"]),
                output_matrix_past=_opt(buf["output_matrix_past"]),
                output_matrix_future=_opt(buf["output_matrix_future"]),
                input_slack_past=_opt(buf["input_slack_past"]),
                input_slack_future=_opt(buf["input_slack_future"]),
                output_slack_past=_opt(buf["output_slack_past"]),
                output_slack_future=_opt(buf["output_slack_future"]),
                dataset_labels=_opt(buf["dataset_labels"]),
            )

        self._log = ExperimentLog(
            experiment=experiment_arrays,
            dpc=dpc_arrays,
            context=merged_context,
        )
        return self._log
