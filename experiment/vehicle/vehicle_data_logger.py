import os
import csv
import json
import gc
from datetime import datetime
from typing import Any, Dict, List, Optional, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import logging
topic = "vehicle_datalogger"


class CustomVehicleLogger:
    """
    Vehicle logger modeled after the drone CustomLogger *scheme*:
    - tracked stats registry + stats_log() -> stats/stats.log (jsonl)
    - per-metric timeseries CSVs in stats/
    - aggregated summary CSV in stats/
    - deferred summaries via log_summary()
    - plot(): 2D XY with optional yaw arrows

    Vehicle-native log() signature:
        log(step, obs, action, reference=None, extra_data=None)
    where obs is obs["agent_0"] with dynamic_state keys:
        pose_x, pose_y, pose_theta, linear_vel_x
    """

    def __init__(
        self,
        logging_freq_hz: float,
        output_folder: str = "results",
        duration_sec: float = 0.0,
        tracked_stats: Optional[Iterable[str]] = None,
        plot_yaw_arrows: bool = False,
        yaw_arrow_stride: int = 25,
        yaw_arrow_length: float = 0.4,
    ) -> None:
        self.LOGGING_FREQ_HZ = float(logging_freq_hz)
        self.OUTPUT_FOLDER = output_folder
        self.DURATION_SEC = float(duration_sec)

        self.plot_yaw_arrows = bool(plot_yaw_arrows)
        self.yaw_arrow_stride = int(yaw_arrow_stride)
        self.yaw_arrow_length = float(yaw_arrow_length)

        os.makedirs(self.OUTPUT_FOLDER, exist_ok=True)

        # ---- tracked stats (same scheme as drone) ----
        initial = list(tracked_stats) if tracked_stats is not None else []
        self.tracked_stats = set(initial)
        self.stats: Dict[str, List[Any]] = {k: [] for k in self.tracked_stats}
        self.stats_events: List[Dict[str, Any]] = []

        self.logger = logging.getLogger(topic)

        # Stats subfolder
        self.stats_folder = os.path.join(self.OUTPUT_FOLDER, "stats")
        os.makedirs(self.stats_folder, exist_ok=True)

        self.stats_log_path = os.path.join(self.stats_folder, "stats.log")  # jsonl of events
        self.stats_summary_aggregated_path = os.path.join(self.stats_folder, "stats-summary-aggregated.csv")

        self._stats_log_file = open(self.stats_log_path, "a", encoding="utf-8", buffering=1)

        # deferred summary storage
        self._deferred_summary: Optional[Dict[str, Any]] = None

        # ---- time series buffers ----
        self.steps: List[int] = []
        self.timestamps: List[float] = []
        self.agent_index: List[float] = []

        self.pose_x: List[float] = []
        self.pose_y: List[float] = []
        self.pose_yaw: List[float] = []
        self.linear_vel_x: List[float] = []

        self.steerv: List[float] = []
        self.accl: List[float] = []

        # optional reference buffers (if you pass reference)
        self.ref_x: List[float] = []
        self.ref_y: List[float] = []
        self.ref_yaw: List[float] = []
        self.ref_v: List[float] = []

    # ---------------- utilities ----------------

    @staticmethod
    def _to_python(val):
        if isinstance(val, dict):
            return {k: CustomVehicleLogger._to_python(v) for k, v in val.items()}
        if isinstance(val, list):
            return [CustomVehicleLogger._to_python(v) for v in val]
        if isinstance(val, np.ndarray):
            return val.tolist()
        if hasattr(val, "item"):
            try:
                return val.item()
            except Exception:
                return val
        return val

    @staticmethod
    def _flatten_dict(d, parent_key="", sep="."):
        items = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(CustomVehicleLogger._flatten_dict(v, new_key, sep=sep))
            else:
                items[new_key] = v
        return items

    # ---------------- tracked stats ----------------

    def add_tracked_stat(self, name: str):
        if name is None:
            raise ValueError("name cannot be None")
        if isinstance(name, (list, tuple, set)):
            for n in name:
                self.add_tracked_stat(n)
            return
        if not isinstance(name, str):
            raise TypeError(f"Tracked stat name must be a string, got {type(name)}")
        if name in self.tracked_stats or name in self.stats:
            raise KeyError(f"Tracked stat '{name}' already exists.")
        self.tracked_stats.add(name)
        self.stats[name] = []

    def add_tracked_stats(self, names: Iterable[str]):
        if not hasattr(names, "__iter__") or isinstance(names, str):
            raise TypeError("add_tracked_stats expects an iterable of strings")
        for n in names:
            self.add_tracked_stat(n)

    # ---------------- logging ----------------

    def stats_log(self, data_dict: Optional[Dict[str, Any]] = None):
        data_dict = data_dict or {}
        unknown_keys = []

        event = {"timestamp": datetime.now().isoformat()}
        for key, value in data_dict.items():
            if key in self.tracked_stats:
                self.stats[key].append(value)
                event[key] = value
            else:
                unknown_keys.append(key)
                event[key] = value

        event = {k: self._to_python(v) for k, v in event.items()}
        self.stats_events.append(event)
        try:
            self._stats_log_file.write(json.dumps(event) + "\n")
        except Exception:
            self.logger.warning("[CustomVehicleLogger] Failed to write to stats.log")

        if unknown_keys:
            msg = f"[CustomVehicleLogger] Warning: Untracked stat keys provided: {unknown_keys}"
            self.logger.warning(msg)
            print(msg)

    def log_summary(self, summary_dict: Optional[Dict[str, Any]]):
        summary_dict = summary_dict or {}
        summary_flat = self._flatten_dict(self._to_python(summary_dict))
        flat = {"timestamp": datetime.now().isoformat(), **summary_flat}
        if self._deferred_summary is None:
            self._deferred_summary = {}
        self._deferred_summary.update(flat)

    def log(
            self,
            agent_index: int,
            timestamp_s: float,
            state: np.ndarray,
            control: np.ndarray = np.zeros(2),
            extra_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Per-step logger call (single, consistent API).

        Expected:
          state   = [x, y, v, yaw]  (shape (4,) or more; first 4 are used)
          control = [steering, accel] (shape (2,) or more; first 2 are used)

        This intentionally mirrors the structure of the drone logger:
          - record the core signals
          - then forward extra_data to stats_log()
        """

        # --- step/time bookkeeping (keep both, because your plots/stats use them) ---
        self.steps.append(int(len(self.steps)))
        self.timestamps.append(float(timestamp_s))

        # --- unpack state ---
        state_array = np.asarray(state, dtype=float).reshape(-1)
        pos_x = float(state_array[0]) if state_array.size > 0 else np.nan
        pos_y = float(state_array[1]) if state_array.size > 1 else np.nan
        speed = float(state_array[2]) if state_array.size > 2 else np.nan
        yaw = float(state_array[3]) if state_array.size > 3 else np.nan

        self.pose_x.append(pos_x)
        self.pose_y.append(pos_y)
        self.pose_yaw.append(yaw)
        self.linear_vel_x.append(speed)

        # --- unpack control ---
        control_array = np.asarray(control, dtype=float).reshape(-1)
        steering = float(control_array[0]) if control_array.size > 0 else np.nan
        accel = float(control_array[1]) if control_array.size > 1 else np.nan

        self.steerv.append(steering)
        self.accl.append(accel)

        # --- keep agent index if you want multi-agent later (otherwise harmless) ---
        if hasattr(self, "agent_index"):
            self.agent_index.append(int(agent_index))

        # --- match drone logger behavior: extra_data goes to stats_log ---
        if extra_data:
            self.stats_log(extra_data)

    def to_inputs_outputs_array(self) -> np.ndarray:
        """
        Returns rows in the exact order: [t, x, y, v, yaw, steering, accel]
        """
        return np.column_stack([
            np.asarray(self.timestamps, dtype=np.float64),
            np.asarray(self.agent_index, dtype=np.int32),
            np.asarray(self.accl, dtype=np.float64),
            np.asarray(self.steerv, dtype=np.float64),
            np.asarray(self.pose_x, dtype=np.float64),
            np.asarray(self.pose_y, dtype=np.float64),
            np.asarray(self.linear_vel_x, dtype=np.float64),
            np.asarray(self.pose_yaw, dtype=np.float64),
        ])

    # ---------------- saving ----------------

    def save_as_csv(self, stem: str = "vehicle_log") -> None:
        path = os.path.join(self.OUTPUT_FOLDER, f"{stem}.csv")
        df = pd.DataFrame(
            {
                "step": self.steps,
                "t": self.timestamps,
                "pose_x": self.pose_x,
                "pose_y": self.pose_y,
                "pose_yaw": self.pose_yaw,
                "linear_vel_x": self.linear_vel_x,
                "steerv": self.steerv,
                "accl": self.accl,
            }
        )
        # optional refs
        if self.ref_x:
            df["ref_x"] = self.ref_x
            df["ref_y"] = self.ref_y
            df["ref_yaw"] = self.ref_yaw
            df["ref_v"] = self.ref_v

        df.to_csv(path, index=False)
        self.logger.info(f"[CustomVehicleLogger] Wrote main vehicle log to {path}")

    def _write_aggregated_summary_csv(self, final_summary: Dict[str, Any]):
        rows = {}

        for key, values in self.stats.items():
            if not values:
                continue
            if isinstance(values[0], dict):
                subkeys = sorted({sk for v in values for sk in v.keys()})
                for sk in subkeys:
                    arr = []
                    for v in values:
                        try:
                            arr.append(float(v.get(sk, None)))
                        except Exception:
                            pass
                    arr = np.array(arr, dtype=float) if arr else np.array([])
                    if arr.size == 0:
                        continue
                    rows[f"{key}.{sk}"] = {
                        "mean": float(np.mean(arr)),
                        "spread": float(np.std(arr, ddof=0)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                    }
            else:
                arr = []
                for v in values:
                    try:
                        arr.append(float(v))
                    except Exception:
                        pass
                arr = np.array(arr, dtype=float) if arr else np.array([])
                if arr.size == 0:
                    continue
                rows[key] = {
                    "mean": float(np.mean(arr)),
                    "spread": float(np.std(arr, ddof=0)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                }

        for k, v in final_summary.items():
            if k == "timestamp":
                continue
            if k in rows:
                continue
            try:
                numeric = float(v)
                rows[k] = {"mean": numeric, "spread": 0.0, "min": numeric, "max": numeric}
            except Exception:
                rows[k] = {"mean": str(v), "spread": "", "min": "", "max": ""}

        keys_sorted = sorted(rows.keys())
        if not keys_sorted:
            return

        with open(self.stats_summary_aggregated_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "mean", "spread", "min", "max"])
            for k in keys_sorted:
                r = rows[k]
                w.writerow([k, r.get("mean", ""), r.get("spread", ""), r.get("min", ""), r.get("max", "")])

        self.logger.info(f"[CustomVehicleLogger] Wrote aggregated summary CSV to {self.stats_summary_aggregated_path}")

    def save_stats(self):
        # per-stat timeseries CSVs
        for key, values in self.stats.items():
            csvfile = os.path.join(self.stats_folder, f"{key}-timeseries.csv")
            if values and isinstance(values[0], dict):
                subkeys = sorted({sk for v in values for sk in v.keys()})
                with open(csvfile, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["step"] + subkeys)
                    for i, v in enumerate(values):
                        w.writerow([i] + [v.get(sk, "") for sk in subkeys])
            else:
                with open(csvfile, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["step", key])
                    for i, v in enumerate(values):
                        w.writerow([i, v])

        # final summary = last values + deferred summary
        final_summary = {}
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            if isinstance(last_val, dict):
                for subk, subv in last_val.items():
                    final_summary[f"{key}.{subk}"] = self._to_python(subv)
            else:
                final_summary[key] = self._to_python(last_val)

        if self._deferred_summary:
            deferred = {k: v for k, v in self._deferred_summary.items() if k != "timestamp"}
            final_summary.update(deferred)

        final_summary = {"timestamp": datetime.now().isoformat(), **final_summary}
        self._write_aggregated_summary_csv(final_summary)

    # ---------------- plotting ----------------

    def plot(self):
        """
        2D XY plot + optional yaw arrows.
        Saves: OUTPUT_FOLDER/vehicle_xy.png
        """
        if len(self.pose_x) < 2:
            self.logger.info("[CustomVehicleLogger] No trajectory to plot.")
            return

        x = np.asarray(self.pose_x, dtype=float)
        y = np.asarray(self.pose_y, dtype=float)
        yaw = np.asarray(self.pose_yaw, dtype=float)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111)

        ax.plot(x, y, linewidth=1.8, label="trajectory")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("Vehicle trajectory")

        if self.plot_yaw_arrows and len(yaw) == len(x):
            stride = max(1, self.yaw_arrow_stride)
            idx = np.arange(0, len(x), stride)

            u = np.cos(yaw[idx])
            v = np.sin(yaw[idx])

            # Quiver uses vector magnitude; we normalize and scale by yaw_arrow_length
            ax.quiver(
                x[idx],
                y[idx],
                u,
                v,
                angles="xy",
                scale_units="xy",
                scale=1.0 / max(1e-6, self.yaw_arrow_length),
                width=0.003,
                alpha=0.8,
                label="yaw",
            )

        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")

        out = os.path.join(self.OUTPUT_FOLDER, "vehicle_xy.png")
        plt.tight_layout()
        try:
            plt.savefig(out, dpi=150)
            self.logger.info(f"[CustomVehicleLogger] Saved plot to {out}")
        finally:
            plt.close(fig)

    # ---------------- close ----------------

    def close(self):
        try:
            if hasattr(self, "_stats_log_file") and not self._stats_log_file.closed:
                self._stats_log_file.flush()
                self._stats_log_file.close()
        except Exception:
            pass

        try:
            plt.close("all")
        except Exception:
            pass

        try:
            gc.collect()
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass