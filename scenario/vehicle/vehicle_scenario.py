from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np


@dataclass
class VehicleScenario:
    name: str
    root: Path
    start_idx: int

    track_dir: Path
    map_yaml: Path
    map_png: Path
    raceline_csv: Optional[Path]
    centerline_csv: Optional[Path]

    # loaded data (optional)
    raceline_cols: Optional[np.ndarray] = None
    raceline_data: Optional[np.ndarray] = None
    centerline_cols: Optional[np.ndarray] = None
    centerline_data: Optional[np.ndarray] = None

    @classmethod
    def from_cfg(cls, cfg: Any) -> "VehicleScenario":
        tcfg = cfg.experiment.track
        name = str(tcfg.name)
        root = Path(str(tcfg.root))
        start_idx = int(getattr(tcfg, "start_idx", 0))

        track_dir = (root / name).resolve()

        map_yaml = cls._pick_existing(
            track_dir / f"{name}_map.yaml",
            track_dir / f"{name}.yaml",
        )
        map_png = cls._pick_existing(
            track_dir / f"{name}_map.png",
            track_dir / f"{name}.png",
        )

        raceline_csv = cls._pick_existing_optional(
            track_dir / f"{name}_raceline.csv",
            track_dir / f"{name}_raceline.csv",  # same, but keep pattern consistent
        )
        centerline_csv = cls._pick_existing_optional(
            track_dir / f"{name}_centerline.csv",
            track_dir / f"{name}_centerline.csv",
        )

        sc = cls(
            name=name,
            root=root,
            start_idx=start_idx,
            track_dir=track_dir,
            map_yaml=map_yaml,
            map_png=map_png,
            raceline_csv=raceline_csv,
            centerline_csv=centerline_csv,
        )
        sc.load()  # eager-load geometry
        return sc

    def load(self) -> None:
        if self.raceline_csv is not None:
            self.raceline_data, self.raceline_cols = self._load_csv_matrix(self.raceline_csv)
            self.raceline_col_idx = {name: i for i, name in enumerate(self.raceline_cols)}
            self.raceline_data[:, 3] += np.pi / 2
        else:
            self.raceline = None

        if self.centerline_csv is not None:
            self.centerline_data, self.centerline_cols = self._load_csv_matrix(self.centerline_csv)
            self.centerline_col_idx = {name: i for i, name in enumerate(self.centerline_cols)}
        else:
            self.centerline = None

    def get_initial_pose(self) -> np.ndarray:
        """
        Returns (1,3) pose: [x, y, yaw].
        Uses raceline if available, else centerline.
        """
        data = self.raceline_data if self.raceline_data is not None else self.centerline_data
        if data is None:
            raise RuntimeError("Scenario has neither raceline nor centerline loaded.")

        idx = int(np.clip(self.start_idx, 0, data.shape[0] - 1))

        # F1TENTH racetracks typically: columns [s, x, y, yaw, ...] (varies slightly)
        # We support both common layouts:
        # - x,y in columns (1,2)
        # - yaw in column 3 if present, else 0.0
        x = float(data[idx, 1])
        y = float(data[idx, 2])
        yaw = float(data[idx, 3]) if data.shape[1] > 3 else 0.0
        v = float(data[idx, 5])

        return np.array([[x, y, yaw, 0.0, v]], dtype=float)

    # ---------- helpers ----------

    @staticmethod
    def _pick_existing(*candidates: Path) -> Path:
        for p in candidates:
            if p.exists():
                return p
        raise FileNotFoundError(f"None of these files exist: {[str(c) for c in candidates]}")

    @staticmethod
    def _pick_existing_optional(*candidates: Path) -> Optional[Path]:
        for p in candidates:
            if p.exists():
                return p
        return None

    @staticmethod
    def _load_csv_matrix(path: Path):
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

        header_line = None
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith("#"):
                if s.startswith("#") and any(c.isalpha() for c in s):
                    header_line = s.lstrip("#").strip()
                continue
            break

        if header_line is None:
            raise ValueError(f"No header found in {path}")

        cols = [c.strip() for c in header_line.split(";")]

        data = np.genfromtxt(
            str(path),
            delimiter=";",
            comments="#",
            skip_header=1,
            dtype=float,
        )

        if data.ndim == 1:
            data = data[None, :]

        return data, cols