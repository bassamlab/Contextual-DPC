from dataclasses import dataclass
from typing import Optional, Dict, Any, Union
import numpy as np
from pathlib import Path


@dataclass(frozen=True)
class ExperimentLog:
    context: Dict[str, Any]
    experiment: Optional[Dict[str, np.ndarray]] = None
    dpc: Optional[Dict[str, np.ndarray]] = None

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def slice(self, start: int = 0, end: Optional[int] = None) -> "ExperimentLog":
        sl = slice(start, end)

        def _slice_block(block):
            return {k: v[sl] if v is not None else None for k, v in block.items()}

        return ExperimentLog(
            context=self.context,
            experiment=None if self.experiment is None else _slice_block(self.experiment),
            dpc=None if self.dpc is None else _slice_block(self.dpc),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        arrays = {"context": self.context}

        if self.experiment is not None:
            arrays.update({f"experiment/{k}": v for k, v in self.experiment.items() if v is not None})

        if self.dpc is not None:
            arrays.update({f"dpc/{k}": v for k, v in self.dpc.items() if v is not None})

        np.savez_compressed(path, **arrays)

    def save_legacy(
        self,
        path: Union[str, Path],
        *,
        agent_index: int = 0,
    ) -> np.ndarray:
        if self.experiment is None:
            raise ValueError("Cannot export legacy format: no experiment steps were logged.")

        exp = self.experiment
        t        = np.asarray(exp["time"],        dtype=np.float64)
        T        = t.shape[0]
        agent_col = np.full((T,), agent_index,    dtype=np.int32)
        x        = np.asarray(exp["state"][:, 0], dtype=np.float64)
        y        = np.asarray(exp["state"][:, 1], dtype=np.float64)
        v        = np.asarray(exp["state"][:, 2], dtype=np.float64)
        yaw      = np.asarray(exp["state"][:, 3], dtype=np.float64)
        steering = np.asarray(exp["input"][:, 0], dtype=np.float64)
        accel    = np.asarray(exp["input"][:, 1], dtype=np.float64)

        arr = np.column_stack([t, agent_col, accel, steering, x, y, v, yaw])
        np.save(Path(path), arr)
        return arr

    @staticmethod
    def load(path: Union[str, Path]) -> "ExperimentLog":
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        keys = set(data.keys())

        def _load_block(prefix):
            block_keys = [k for k in keys if k.startswith(f"{prefix}/")]
            if not block_keys:
                return None
            return {k[len(prefix) + 1:]: data[k] for k in block_keys}

        return ExperimentLog(
            context=data["context"].item(),
            experiment=_load_block("experiment"),
            dpc=_load_block("dpc"),
        )