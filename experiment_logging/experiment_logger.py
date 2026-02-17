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

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_experiment_step(
        self,
        *,
        t: float,
        state: np.ndarray,
        input: np.ndarray,
        reference: Optional[np.ndarray] = None,
        output: Optional[np.ndarray] = None,
    ) -> None:
        if self._experiment_buf is None:
            self._experiment_buf = {
                "time": [],
                "state": [],
                "input": [],
                "reference": [],
                "output": [],
            }
        self._experiment_buf["time"].append(t)
        self._experiment_buf["state"].append(state)
        self._experiment_buf["input"].append(input)
        self._experiment_buf["reference"].append(reference)
        self._experiment_buf["output"].append(output)

    def log_dpc_step(
        self,
        *,
        t: float,
        # TODO: add DPC-specific fields here
    ) -> None:
        if self._dpc_buf is None:
            self._dpc_buf = {
                "time": [],
                # TODO: add DPC-specific fields here
            }
        self._dpc_buf["time"].append(t)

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

        experiment_arrays = None
        if self.has_experiment_steps:
            buf = self._experiment_buf
            experiment_arrays = dict(
                time=np.asarray(buf["time"]),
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
                # TODO: add DPC-specific fields here
            )

        self._log = ExperimentLog(
            experiment=experiment_arrays,
            dpc=dpc_arrays,
            context=context,
        )
        return self._log