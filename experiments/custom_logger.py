import os
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List
from gym_pybullet_drones.utils.Logger import Logger
from cycler import cycler


@dataclass
class PoseEntry:
    drone: int
    step: Optional[int]
    x: float
    y: float
    z: float


@dataclass
class TrackingEntry:
    drone: int
    step: Optional[int]
    tracking_error: float


class CustomLogger(Logger):
    def __init__(self, logging_freq_hz, output_folder="results", num_drones=1, duration_sec=0, colab=False, tracked_stats=None):
        super().__init__(logging_freq_hz, output_folder, num_drones, duration_sec, colab)
        # tracked_stats can be None, iterable of names, or a single name
        initial = tracked_stats or []
        # keep a set for fast membership tests
        self.tracked_stats = set(initial)
        # stats holds time series lists for each tracked stat
        self.stats = {k: [] for k in self.tracked_stats}
        self.stats_events = []
        self.logger = logging.getLogger("experiment.stats")
        # Stats subfolder
        self.stats_folder = os.path.join(self.OUTPUT_FOLDER, "stats")
        os.makedirs(self.stats_folder, exist_ok=True)

        # Single file for logging events (JSONL)
        self.stats_log_path = os.path.join(self.stats_folder, "stats.log")  # jsonl of events

        # New aggregated summary CSV where rows are metric entries and columns are mean, spread, min, max
        self.stats_summary_aggregated_path = os.path.join(self.stats_folder, "stats-summary-aggregated.csv")

        # Open file handle for append (line-buffered) for events only
        self._stats_log_file = open(self.stats_log_path, "a", encoding="utf-8", buffering=1)

        # NEW: deferred summary storage and written flag
        # All summaries are deferred now and merged into save_stats final summary
        self._deferred_summary = None
        self._summary_written = False

        # prediction storage (list of dataclass entries with x,y,z per step, optionally per drone)
        # Each appended PoseEntry is PoseEntry(drone, step, x, y, z)
        self.predicted_positions: List[PoseEntry] = []
        self.measured_positions: List[PoseEntry] = []
        # reference positions logged (if provided) -- keep as PoseEntry if used
        self.reference_positions: List[PoseEntry] = []
        # tracking error entries (TrackingEntry) - kept for backward compatibility
        self.tracking_entries: List[TrackingEntry] = []

    def log(self, drone: int, timestamp, state, control=np.zeros(12), extra_data=None):
        super().log(drone, timestamp, state, control)
        if extra_data:
            self.stats_log(extra_data)

    @staticmethod
    def _to_python(val):
        # Recursively convert numpy scalars and arrays to Python types
        if isinstance(val, dict):
            return {k: CustomLogger._to_python(v) for k, v in val.items()}
        if isinstance(val, list):
            return [CustomLogger._to_python(v) for v in val]
        if isinstance(val, np.ndarray):
            return val.tolist()
        if hasattr(val, "item"):
            try:
                return val.item()
            except Exception:
                return val
        return val

    def add_tracked_stat(self, name):
        if name is None:
            raise ValueError("name cannot be None")

        if isinstance(name, (list, tuple, set)):
            for n in name:
                self.add_tracked_stat(n)
            return

        if not isinstance(name, str):
            raise TypeError(f"Tracked stat name must be a string, got {type(name)}")

        if name in self.tracked_stats or name in self.stats:
            raise KeyError(f"Tracked stat '{name}' already exists. Aborting to avoid duplicate keys.")

        self.tracked_stats.add(name)
        self.stats[name] = []

    def add_tracked_stats(self, names):
        if not hasattr(names, '__iter__') or isinstance(names, str):
            raise TypeError("add_tracked_stats expects an iterable of strings")
        for n in names:
            self.add_tracked_stat(n)

    def stats_log(self, data_dict=None):
        if data_dict is None:
            data_dict = {}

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
        self._stats_log_file.write(json.dumps(event) + "\n")
        if unknown_keys:
            warning_msg = f"[CustomLogger] Warning: Untracked stat keys provided: {unknown_keys}"
            self.logger.warning(warning_msg)
            print(warning_msg)

    @staticmethod
    def _flatten_dict(d, parent_key="", sep="."):
        items = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(CustomLogger._flatten_dict(v, new_key, sep=sep))
            else:
                items[new_key] = v
        return items

    def log_summary(self, summary_dict, write_now=True):
        """
        Log a summary.

        NOTE: Immediate writes to stats-summary.jsonl and stats-summary.csv have been removed.
        Summaries are now always deferred: they are merged into a single final summary and written on save().
        Calling log_summary(...) will merge the provided summary into the deferred summary.
        """
        if summary_dict is None:
            summary_dict = {}

        summary_flat = self._flatten_dict(self._to_python(summary_dict))

        # Add timestamp (user-call timestamp) into the flat dict; the final summary will get a fresh timestamp
        flat = {"timestamp": datetime.now().isoformat(), **summary_flat}

        # Store/merge to deferred summary (don't write to per-run json/csv anymore)
        if self._deferred_summary is None:
            self._deferred_summary = {}
        self._deferred_summary.update(flat)
        self._summary_written = True  # indicate that the user provided a summary (so we don't create duplicates)
        self.logger.info("[CustomLogger] Summary deferred (will be merged and written on save()).")

    def save(self):
        super().save()
        self.save_stats()
        try:
            self._stats_log_file.close()
        except Exception:
            pass

    def save_as_csv(self, comment: str = ""):
        super().save_as_csv()
        self.save_stats()

    def plot_state_window(self, ax, t, states, label, idx, drones,
                          ref_idx=None, max_timesteps=None,
                          linewidth=2.5, color_actual='#d62728', color_ref='black', style_ref='--',
                          fontdict=None):
        # (unchanged plotting method...)
        max_timesteps = max_timesteps or states.shape[2]
        for j in range(drones):
            ax.plot(t, states[j, idx, :max_timesteps], color=color_actual, linewidth=linewidth, label=f"drone_{j} actual")
            if ref_idx is not None:
                ref_vals = self.controls[j, ref_idx, :max_timesteps]
                ax.plot(t, ref_vals, color=color_ref, linestyle=style_ref, linewidth=linewidth,
                        label=f"drone_{j} ref")
        ax.set_ylabel(label, **(fontdict or {}))
        ax.tick_params(axis='both', labelsize=fontdict.get('fontsize', 14) if fontdict else 14)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(fontsize=fontdict.get('fontsize', 14) if fontdict else 14, loc='upper right', frameon=True)

    def log_prediction(self, predicted, measured, reference=None, step=None, drone=0):
        """
        Record one predicted head (x,y,z) and the measured position (x,y,z) at the same timestep.
        Also optionally record tracking error (measured vs provided reference).

        predicted: sequence or tuple (x,y,z) - predicted head from planner for the immediate step
        measured: sequence or tuple (x,y,z) - measured position (from obs)
        reference: optional sequence or tuple (x,y,z) - reference/target position to compute tracking error
        step: optional step index (int)
        drone: drone index
        """
        try:
            px, py, pz = (float(predicted[0]), float(predicted[1]), float(predicted[2]))
        except Exception:
            raise ValueError("predicted must be an iterable of three numeric values")

        try:
            mx, my, mz = (float(measured[0]), float(measured[1]), float(measured[2]))
        except Exception:
            raise ValueError("measured must be an iterable of three numeric values")

        entry_pred = PoseEntry(drone=int(drone),
                               step=int(step) if step is not None else None,
                               x=px, y=py, z=pz)
        entry_meas = PoseEntry(drone=int(drone),
                               step=int(step) if step is not None else None,
                               x=mx, y=my, z=mz)
        self.predicted_positions.append(entry_pred)
        self.measured_positions.append(entry_meas)

        if reference is not None:
            try:
                rx, ry, rz = (float(reference[0]), float(reference[1]), float(reference[2]))
                # keep reference as PoseEntry so we can compute per-step components later
                tref_entry = PoseEntry(drone=int(drone),
                                       step=int(step) if step is not None else None,
                                       x=rx, y=ry, z=rz)
                self.reference_positions.append(tref_entry)
                # also keep a scalar tracking entry to preserve backward compatibility
                tracking_err = float(np.linalg.norm(np.array([mx, my, mz]) - np.array([rx, ry, rz])))
                self.tracking_entries.append(TrackingEntry(drone=int(drone),
                                                           step=int(step) if step is not None else None,
                                                           tracking_error=tracking_err))
            except Exception:
                self.logger.warning("[CustomLogger] reference provided but failed to parse for tracking error calculation")

    # ---------------- Private helpers (converted from inner helpers) ----------------
    def _df_to_csv(self, df: pd.DataFrame, path: str):
        try:
            df.to_csv(path, index=False)
        except Exception:
            self.logger.exception(f"[CustomLogger] Failed to write CSV {path}")

    def _compute_prediction_errors(self, px: np.ndarray, py: np.ndarray, pz: np.ndarray,
                                   mx: np.ndarray, my: np.ndarray, mz: np.ndarray):
        """
        Compute per-step prediction errors (component-wise and absolute).
        NOTE: this returns raw per-step error arrays but does NOT compute aggregates.
        Aggregation is left to the aggregated summary writer.
        """
        err_x = px - mx
        err_y = py - my
        err_z = pz - mz
        abs_err = np.sqrt(err_x ** 2 + err_y ** 2 + err_z ** 2)
        return err_x, err_y, err_z, abs_err

    def _plot_prediction_drone(self, px, py, pz, mx, my, mz, position_error, drone_idx):
        fig = plt.figure(figsize=(14, 8))
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        ax1.plot(px, py, pz, 'b--', linewidth=2, label='Predicted', marker='o', markersize=3)
        ax1.plot(mx, my, mz, 'r-', linewidth=2, label='Measured', marker='s', markersize=3)
        ax1.set_xlabel('X Position'); ax1.set_ylabel('Y Position'); ax1.set_zlabel('Z Position')
        ax1.set_title(f'Drone {drone_idx} 3D Trajectory Comparison (prediction vs realized)'); ax1.legend(); ax1.grid(True)

        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(px, py, 'b--', linewidth=2, label='Predicted', marker='o', markersize=4)
        ax2.plot(mx, my, 'r-', linewidth=2, label='Measured', marker='s', markersize=4)
        ax2.set_xlabel('X Position'); ax2.set_ylabel('Y Position'); ax2.set_title('XY Trajectory Comparison'); ax2.legend(); ax2.grid(True); ax2.axis('equal')

        ax3 = fig.add_subplot(2, 3, 3)
        time_steps = np.arange(px.size)
        ax3.plot(time_steps, position_error, 'g-', linewidth=2, marker='d', markersize=4)
        ax3.set_xlabel('Time Step'); ax3.set_ylabel('Position Error (prediction vs realized)'); ax3.set_title('Prediction Error Over Time'); ax3.grid(True)

        ax4 = fig.add_subplot(2, 3, 4)
        ax4.plot(time_steps, px, 'b--', linewidth=2, label='Predicted X'); ax4.plot(time_steps, mx, 'r-', linewidth=2, label='Measured X')
        ax4.set_xlabel('Time Step'); ax4.set_ylabel('X Position'); ax4.set_title('X Position Comparison'); ax4.legend(); ax4.grid(True)

        ax5 = fig.add_subplot(2, 3, 5)
        ax5.plot(time_steps, py, 'b--', linewidth=2, label='Predicted Y'); ax5.plot(time_steps, my, 'r-', linewidth=2, label='Measured Y')
        ax5.set_xlabel('Time Step'); ax5.set_ylabel('Y Position'); ax5.set_title('Y Position Comparison'); ax5.legend(); ax5.grid(True)

        ax6 = fig.add_subplot(2, 3, 6)
        ax6.plot(time_steps, pz, 'b--', linewidth=2, label='Predicted Z'); ax6.plot(time_steps, mz, 'r-', linewidth=2, label='Measured Z')
        ax6.set_xlabel('Time Step'); ax6.set_ylabel('Z Position'); ax6.set_title('Z Position Comparison'); ax6.legend(); ax6.grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.OUTPUT_FOLDER, f"pred_vs_meas_drone{drone_idx}.png")
        try:
            fig.savefig(plot_path)
            self.logger.info(f"[CustomLogger] Saved prediction vs measured plot for drone {drone_idx} to {plot_path}")
        except Exception:
            self.logger.exception(f"[CustomLogger] Failed to save plot for drone {drone_idx}")
        finally:
            plt.close(fig)

    def _save_tracking_csv(self, d: int):
        """
        Save per-step tracking components (rx,ry,rz vs meas mx,my,mz) and compute per-step errors:
        err_x = mx - rx, err_y = my - ry, err_z = mz - rz, abs_err = norm(err_x,err_y,err_z).

        This function writes the per-step CSV with components and absolute error and appends
        per-step error dicts to self.stats under key 'drone{d}.[LOG-TRAC].tracking' so the final summarizer
        (the aggregated CSV writer) can compute mean/spread/min/max over those per-step entries.

        IMPORTANT: Do NOT compute final aggregated statistics here (mean/max/etc.). Those are left
        to the aggregator which will compute them consistently from self.stats or the per-step CSV.
        """
        refs = [e for e in self.reference_positions if e.drone == d]
        meas = [e for e in self.measured_positions if e.drone == d]
        min_len = min(len(refs), len(meas))
        if min_len == 0:
            return None

        rx = np.array([r.x for r in refs[:min_len]], dtype=float)
        ry = np.array([r.y for r in refs[:min_len]], dtype=float)
        rz = np.array([r.z for r in refs[:min_len]], dtype=float)

        mx = np.array([m.x for m in meas[:min_len]], dtype=float)
        my = np.array([m.y for m in meas[:min_len]], dtype=float)
        mz = np.array([m.z for m in meas[:min_len]], dtype=float)

        err_x = mx - rx
        err_y = my - ry
        err_z = mz - rz
        abs_err = np.sqrt(err_x ** 2 + err_y ** 2 + err_z ** 2)

        steps = [(r.step if r.step is not None else i) for i, r in enumerate(refs[:min_len])]
        df_t = pd.DataFrame({
            "step": steps,
            "ref_x": rx, "ref_y": ry, "ref_z": rz,
            "meas_x": mx, "meas_y": my, "meas_z": mz,
            "err_x": err_x, "err_y": err_y, "err_z": err_z,
            "abs_tracking_error": abs_err
        })
        csv_t = os.path.join(self.stats_folder, f"[LOGGER] tracking_error_components_drone{d}.csv")
        self._df_to_csv(df_t, csv_t)
        self.logger.info(f"[CustomLogger] Wrote tracking components CSV for drone {d} to {csv_t}")

        # Append per-step dicts to self.stats so the aggregator computes aggregates later.
        stats_key = f"drone{d}.[LOG-TRAC].tracking"
        if stats_key not in self.stats:
            self.stats[stats_key] = []

        for i in range(min_len):
            entry = {
                "err_x": float(err_x[i]),
                "err_y": float(err_y[i]),
                "err_z": float(err_z[i]),
                "abs_tracking_error": float(abs_err[i])
            }
            self.stats[stats_key].append(entry)

        # Do not compute or return aggregated stats here.
        return None

    # ---------------- End helpers ----------------

    def _save_prediction_plots_and_stats(self):
        """
        Vectorized, pandas-backed implementation:
         - writes per-drone predicted_vs_measured CSV via pandas
         - computes per-step prediction errors and appends them to self.stats under
           'drone{d}.[LOG-PRED].prediction' so the aggregator will compute mean/spread/min/max.
         - plots via the private plotting helper
         - writes tracking per-step component CSVs (err_x, err_y, err_z, abs_err) and appends per-step
           errors into self.stats under 'drone{d}.[LOG-TRAC].tracking' so the aggregator will compute aggregates.
         - IMPORTANT: the logger will not compute aggregated summary statistics for tracking or prediction here;
           aggregation is done centrally by _write_aggregated_summary_csv from self.stats and final_summary.
        """
        if not self.predicted_positions or not self.measured_positions:
            self.logger.info("[CustomLogger] No prediction/measurement data to plot.")
            return

        # determine drones present (include references too)
        drones = sorted({e.drone for e in (self.predicted_positions + self.measured_positions + self.reference_positions + self.tracking_entries)})
        # We DO NOT create per-run aggregated prediction/tracking statistics here.
        # Instead we append per-step entries into self.stats and write per-step CSVs.
        for d in drones:
            preds = [e for e in self.predicted_positions if e.drone == d]
            meas = [e for e in self.measured_positions if e.drone == d]
            min_len = min(len(preds), len(meas))
            if min_len == 0:
                continue

            # convert to numpy arrays (Nx)
            px = np.array([p.x for p in preds[:min_len]], dtype=float)
            py = np.array([p.y for p in preds[:min_len]], dtype=float)
            pz = np.array([p.z for p in preds[:min_len]], dtype=float)
            mx = np.array([m.x for m in meas[:min_len]], dtype=float)
            my = np.array([m.y for m in meas[:min_len]], dtype=float)
            mz = np.array([m.z for m in meas[:min_len]], dtype=float)

            # write predicted_vs_measured CSV using pandas
            csv_pm = os.path.join(self.stats_folder, f"[LOGGER] predicted_vs_measured_drone{d}.csv")
            steps = [(p.step if p.step is not None else i) for i, p in enumerate(preds[:min_len])]
            df_pm = pd.DataFrame({
                "step": steps,
                "pred_x": px,
                "pred_y": py,
                "pred_z": pz,
                "meas_x": mx,
                "meas_y": my,
                "meas_z": mz
            })
            self._df_to_csv(df_pm, csv_pm)

            # compute per-step prediction errors and append to self.stats (no aggregation here)
            err_x, err_y, err_z, abs_err = self._compute_prediction_errors(px, py, pz, mx, my, mz)

            stats_key = f"drone{d}.[LOG-PRED].prediction"
            if stats_key not in self.stats:
                self.stats[stats_key] = []

            for i in range(min_len):
                entry = {
                    "err_x": float(err_x[i]),
                    "err_y": float(err_y[i]),
                    "err_z": float(err_z[i]),
                    "abs_prediction_error": float(abs_err[i])
                }
                self.stats[stats_key].append(entry)

            # also prepare position_error for plotting (absolute prediction error)
            position_error = abs_err

            # plot and save
            self._plot_prediction_drone(px, py, pz, mx, my, mz, position_error, d)

            # write tracking per-step components CSV (if reference/measured pairs exist for this drone)
            # and append per-step errors into self.stats so aggregator can compute aggregates later.
            self._save_tracking_csv(d)

        # IMPORTANT: do not merge any prediction/tracking aggregated metrics into the deferred summary here.
        self.logger.info("[CustomLogger] Per-step prediction and tracking data written; aggregation deferred to summarizer.")

    def _write_aggregated_summary_csv(self, final_summary):
        """
        Write an aggregated summary CSV where rows are metric names and columns are:
        mean, spread (std), min, max.

        Data sources:
        - self.stats: time series for tracked stats (compute mean/spread/min/max).
        - self.tracking entries / predicted/measured time-series were already turned into deferred final_summary
          by _save_prediction_plots_and_stats -> so final_summary may contain single-valued metrics; treat them
          as deterministic (mean=value, spread=0, min=value, max=value).
        """
        rows = {}

        # 1) From self.stats time-series
        for key, values in self.stats.items():
            if not values:
                continue
            # If entries are dicts -> expand per-subkey
            if isinstance(values[0], dict):
                subkeys = sorted({sk for v in values for sk in v.keys()})
                for sk in subkeys:
                    arr = []
                    for v in values:
                        val = v.get(sk, None)
                        try:
                            arr.append(float(val))
                        except Exception:
                            # non-numeric -> skip
                            pass
                    arr = np.array(arr, dtype=float) if arr else np.array([])
                    if arr.size == 0:
                        continue
                    rows[f"{key}.{sk}"] = {
                        "mean": float(np.mean(arr)),
                        "spread": float(np.std(arr, ddof=0)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr))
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
                    "max": float(np.max(arr))
                }

        # 2) From final_summary (single values), add entries not present above
        for k, v in final_summary.items():
            if k == "timestamp":
                continue
            if k in rows:
                continue
            # final_summary values may be non-numeric (strings etc.)
            try:
                numeric = float(v)
                rows[k] = {"mean": numeric, "spread": 0.0, "min": numeric, "max": numeric}
            except Exception:
                # store non-numeric values as string in 'mean' column, leave others empty
                rows[k] = {"mean": str(v), "spread": "", "min": "", "max": ""}

        # Write out CSV with header: metric, mean, spread, min, max
        keys_sorted = sorted(rows.keys())
        if not keys_sorted:
            # nothing to write
            return

        with open(self.stats_summary_aggregated_path, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "mean", "spread", "min", "max"])
            for k in keys_sorted:
                r = rows[k]
                writer.writerow([k, r.get("mean", ""), r.get("spread", ""), r.get("min", ""), r.get("max", "")])

        self.logger.info(f"[CustomLogger] Wrote aggregated summary CSV to {self.stats_summary_aggregated_path}")

    def save_stats(self):
        # Save time series for each stat (per-stat files)
        for key, values in self.stats.items():
            if values and isinstance(values[0], dict):
                subkeys = sorted({sk for v in values for sk in v.keys()})
                csvfile = os.path.join(self.stats_folder, f"{key}-timeseries.csv")
                with open(csvfile, "w", newline='', encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["step"] + subkeys)
                    for i, v in enumerate(values):
                        row = [i]
                        row += [v.get(sk, "") for sk in subkeys]
                        writer.writerow(row)
            else:
                csvfile = os.path.join(self.stats_folder, f"{key}-timeseries.csv")
                with open(csvfile, "w", newline='', encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["step", key])
                    for i, v in enumerate(values):
                        writer.writerow([i, v])

        # Save prediction plots & add deferred stats (prediction and tracking)
        try:
            self._save_prediction_plots_and_stats()
        except Exception:
            self.logger.exception("[CustomLogger] Exception while generating prediction plots/stats", extra={})

        # Build a single final summary (flattened last values per stat)
        final_summary = {}
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            if isinstance(last_val, dict):
                for subkey, subval in last_val.items():
                    final_summary[f"{key}.{subkey}"] = self._to_python(subval)
            else:
                final_summary[key] = self._to_python(last_val)

        # Merge deferred summary if present (deferred keys override)
        if self._deferred_summary:
            # remove the timestamp coming from deferred to use fresh timestamp for final line
            deferred = {k: v for k, v in self._deferred_summary.items() if k != "timestamp"}
            final_summary.update(deferred)

        # Add timestamp for final summary
        final_summary = {"timestamp": datetime.now().isoformat(), **final_summary}

        # Previously this class wrote immediate JSONL and a wide CSV row. Those writes were removed.
        # We'll always persist aggregated summary CSV (per-metric rows) and per-stat timeseries above.
        # If the user explicitly logged a summary earlier, it's already merged into final_summary.

        # Write aggregated summary CSV where rows are metric names and columns are mean, spread, min, max
        try:
            self._write_aggregated_summary_csv(final_summary)
        except Exception:
            self.logger.exception("[CustomLogger] Failed to write aggregated summary CSV", extra={})

        # Print summary to stdout and to logger
        print("==== Experiment Statistics Summary ====")
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            print(f"{key}: {last_val}")
        # also print any deferred summary keys (prediction/tracking stats)
        if self._deferred_summary:
            print("Deferred summary entries (prediction/tracking):")
            for k, v in self._deferred_summary.items():
                print(f"{k}: {v}")
        print("=======================================")
        self.logger.info("==== Experiment Statistics Summary ====")
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            self.logger.info(f"{key}: {last_val}")
        if self._deferred_summary:
            for k, v in self._deferred_summary.items():
                self.logger.info(f"{k}: {v}")
        self.logger.info("=======================================")

    def plot(self, pwm=False, figsize=(22, 14), dpi=150, label_fontsize=18, tick_fontsize=15, title_fontsize=26):
        plt.rc('axes', prop_cycle=(cycler('color', ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']) +
                                   cycler('linestyle', ['-', '--', ':', '-.'])))
        fig, axs = plt.subplots(10, 2, figsize=figsize, dpi=dpi)

        max_timesteps = self.timestamps.shape[1]  # Use actual logged data length
        t = np.arange(0, max_timesteps / self.LOGGING_FREQ_HZ, 1 / self.LOGGING_FREQ_HZ)
        fontdict = {'fontsize': label_fontsize, 'fontweight': 'bold'}

        # Left column - plot actual states and use self.controls as reference where appropriate
        # Positions: controls indices 0,1,2 map to pos_x,pos_y,pos_z
        self.plot_state_window(axs[0, 0], t, self.states[:, :, :max_timesteps], 'x (m)', 0, self.NUM_DRONES,
                               ref_idx=0, max_timesteps=max_timesteps, fontdict=fontdict)
        self.plot_state_window(axs[1, 0], t, self.states[:, :, :max_timesteps], 'y (m)', 1, self.NUM_DRONES,
                               ref_idx=1, max_timesteps=max_timesteps, fontdict=fontdict)
        self.plot_state_window(axs[2, 0], t, self.states[:, :, :max_timesteps], 'z (m)', 2, self.NUM_DRONES,
                               ref_idx=2, max_timesteps=max_timesteps, fontdict=fontdict)
        # RPY: states indices 6,7,8; controls indices 6,7,8 (roll, pitch, yaw commands)
        self.plot_state_window(axs[3, 0], t, self.states[:, :, :max_timesteps], 'r (rad)', 6, self.NUM_DRONES,
                               ref_idx=6, max_timesteps=max_timesteps, fontdict=fontdict)
        self.plot_state_window(axs[4, 0], t, self.states[:, :, :max_timesteps], 'p (rad)', 7, self.NUM_DRONES,
                               ref_idx=7, max_timesteps=max_timesteps, fontdict=fontdict)
        self.plot_state_window(axs[5, 0], t, self.states[:, :, :max_timesteps], 'y (rad)', 8, self.NUM_DRONES,
                               ref_idx=8, max_timesteps=max_timesteps, fontdict=fontdict)
        self.plot_state_window(axs[6, 0], t, self.states[:, :, :max_timesteps], 'wx', 9, self.NUM_DRONES,
                               fontdict=fontdict)
        self.plot_state_window(axs[7, 0], t, self.states[:, :, :max_timesteps], 'wy', 10, self.NUM_DRONES,
                               fontdict=fontdict)
        self.plot_state_window(axs[8, 0], t, self.states[:, :, :max_timesteps], 'wz', 11, self.NUM_DRONES,
                               fontdict=fontdict)
        axs[9, 0].plot(t, t, color='#d62728', linewidth=2.0, label="time")
        axs[9, 0].set_ylabel('time', **fontdict)
        axs[9, 0].tick_params(axis='both', labelsize=tick_fontsize)
        axs[9, 0].grid(True, linestyle=':', alpha=0.7)
        axs[9, 0].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # Right column - velocities and rates
        self.plot_state_window(axs[0, 1], t, self.states[:, :, :max_timesteps], 'vx (m/s)', 3, self.NUM_DRONES,
                               fontdict=fontdict)
        self.plot_state_window(axs[1, 1], t, self.states[:, :, :max_timesteps], 'vy (m/s)', 4, self.NUM_DRONES,
                               fontdict=fontdict)
        self.plot_state_window(axs[2, 1], t, self.states[:, :, :max_timesteps], 'vz (m/s)', 5, self.NUM_DRONES,
                               fontdict=fontdict)

        # rdot, pdot, ydot (computed from logged states)
        for i, (label, idx) in enumerate([('rdot (rad/s)', 6), ('pdot (rad/s)', 7), ('ydot (rad/s)', 8)]):
            row = 3 + i
            for j in range(self.NUM_DRONES):
                if label == 'rdot (rad/s)':
                    data = np.hstack([0, (self.states[j, 6, 1:max_timesteps] - self.states[j, 6,
                                                                               0:max_timesteps - 1]) * self.LOGGING_FREQ_HZ])
                elif label == 'pdot (rad/s)':
                    data = np.hstack([0, (self.states[j, 7, 1:max_timesteps] - self.states[j, 7,
                                                                               0:max_timesteps - 1]) * self.LOGGING_FREQ_HZ])
                elif label == 'ydot (rad/s)':
                    data = np.hstack([0, (self.states[j, 8, 1:max_timesteps] - self.states[j, 8,
                                                                               0:max_timesteps - 1]) * self.LOGGING_FREQ_HZ])
                axs[row, 1].plot(t, data, color='#d62728', linewidth=2.0, label=f"drone_{j}")
            axs[row, 1].set_ylabel(label, **fontdict)
            axs[row, 1].tick_params(axis='both', labelsize=tick_fontsize)
            axs[row, 1].grid(True, linestyle=':', alpha=0.7)
            axs[row, 1].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # RPM/PWM: indices 12..15 in self.states
        for i, (lbl, idx) in enumerate(zip(['RPM0', 'RPM1', 'RPM2', 'RPM3'], [12, 13, 14, 15])):
            row = 6 + i
            for j in range(self.NUM_DRONES):
                if pwm and j > 0:
                    data = (self.states[j, idx, :max_timesteps] - 4070.3) / 0.2685
                    axs[row, 1].plot(t, data, color='#d62728', linewidth=2.0, label=f"drone_{j}")
                else:
                    axs[row, 1].plot(t, self.states[j, idx, :max_timesteps], color='#d62728', linewidth=2.0,
                                     label=f"drone_{j}")
            axs[row, 1].set_ylabel(lbl if not pwm else lbl.replace('RPM', 'PWM'), **fontdict)
            axs[row, 1].tick_params(axis='both', labelsize=tick_fontsize)
            axs[row, 1].grid(True, linestyle=':', alpha=0.7)
            axs[row, 1].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # Only bottom axes get xlabel
        for col in [0, 1]:
            axs[9, col].set_xlabel('time (s)', fontsize=label_fontsize)

        fig.suptitle("Drone Simulation Logs (with Control/Reference from Logger)", fontsize=title_fontsize)
        fig.subplots_adjust(left=0.06, bottom=0.05, right=0.99, top=0.97, wspace=0.15, hspace=0.18)
        if True:
            plt.savefig(os.path.join(self.OUTPUT_FOLDER, 'output_figure.png'), dpi=dpi)
        else:
            plt.show()