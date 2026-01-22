from dataclasses import dataclass
from typing import Optional, Dict, Any, Union
import numpy as np
from pathlib import Path


@dataclass(frozen=True)
class ExperimentLog:
    # --- time series ---
    time: np.ndarray                # (T,)
    state: np.ndarray               # (T, nx)
    input: np.ndarray               # (T, nu)
    reference: Optional[np.ndarray] # (T, ny) or None
    output: Optional[np.ndarray]    # (T, ny) or None

    # optional time series
    input_rate: Optional[np.ndarray]
    slack: Optional[np.ndarray]
    trajectory_weights: Optional[np.ndarray]

    # --- static experiment context ---
    context: Dict[str, Any]

    # ---------- convenience ----------

    def slice(self, start: int = 0, end: Optional[int] = None) -> "ExperimentLog":
        sl = slice(start, end)
        return ExperimentLog(
            time=self.time[sl],
            state=self.state[sl],
            input=self.input[sl],
            reference=None if self.reference is None else self.reference[sl],
            output=None if self.output is None else self.output[sl],
            input_rate=None if self.input_rate is None else self.input_rate[sl],
            slack=None if self.slack is None else self.slack[sl],
            context=self.context,
        )

    # ---------- persistence ----------

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        np.savez_compressed(
            path,
            time=self.time,
            state=self.state,
            input=self.input,
            reference=self.reference,
            output=self.output,
            input_rate=self.input_rate,
            slack=self.slack,
            context=self.context,
        )

    def save_legacy(
            self,
            path: Union[str, Path],
            *,
            agent_index: int = 0,
    ) -> np.ndarray:
        """
        Export legacy inputs_outputs.npy expected by existing loading.py.

        Columns:
          [t, agent_index, accel, steering, x, y, v, yaw]
        """

        t = np.asarray(self.time, dtype=np.float64)
        T = t.shape[0]
        agent_col = np.full((T,), agent_index, dtype=np.int32)

        x = np.asarray(self.state[:, 0], dtype=np.float64)
        y = np.asarray(self.state[:, 1], dtype=np.float64)
        v = np.asarray(self.state[:, 2], dtype=np.float64)
        yaw = np.asarray(self.state[:, 3], dtype=np.float64)

        steering = np.asarray(self.input[:, 0], dtype=np.float64)
        accel = np.asarray(self.input[:, 1], dtype=np.float64)

        arr = np.column_stack([t, agent_col, accel, steering, x, y, v, yaw])

        path = Path(path)
        np.save(path, arr)
        return arr

    @staticmethod
    def load(path: Union[str, Path]) -> "ExperimentLog":
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        return ExperimentLog(
            time=data["time"],
            state=data["state"],
            input=data["input"],
            reference=data["reference"] if "reference" in data else None,
            output=data["output"] if "output" in data else None,
            input_rate=data["input_rate"] if "input_rate" in data else None,
            slack=data["slack"] if "slack" in data else None,
            context=data["context"].item(),
        )