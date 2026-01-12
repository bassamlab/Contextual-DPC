from typing import Optional

import numpy as np
from pathlib import Path

from experiment_logging.experiment_log import ExperimentLog


class ExperimentLogger:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._buf = {
            "time": [],
            "state": [],
            "input": [],
            "reference": [],
            "output": [],
            "input_rate": [],
            "slack": [],
            "trajectory_weights": [],
        }
        self._log = None

    def log_step(
        self,
        *,
        t: float,
        state: np.ndarray,
        input: np.ndarray,
        reference: Optional[np.ndarray] = None,
        output: Optional[np.ndarray] = None,
        input_rate: Optional[np.ndarray] = None,
        slack: Optional[np.ndarray] = None,
        trajectory_weights: Optional[np.ndarray] = None,
    ) -> None:
        self._buf["time"].append(t)
        self._buf["state"].append(state)
        self._buf["input"].append(input)
        self._buf["reference"].append(reference)
        self._buf["output"].append(output)
        self._buf["input_rate"].append(input_rate)
        self._buf["slack"].append(slack)
        self._buf["trajectory_weights"].append(trajectory_weights)

    def finalize(self, context: dict) -> ExperimentLog:
        def _opt(arr):
            return None if all(v is None for v in arr) else np.asarray(arr)

        self._log = ExperimentLog(
            time=np.asarray(self._buf["time"]),
            state=np.asarray(self._buf["state"]),
            input=np.asarray(self._buf["input"]),
            reference=_opt(self._buf["reference"]),
            output=_opt(self._buf["output"]),
            input_rate=_opt(self._buf["input_rate"]),
            slack=_opt(self._buf["slack"]),
            trajectory_weights=_opt(self._buf["trajectory_weights"]),
            context=context,
        )
        return self._log

