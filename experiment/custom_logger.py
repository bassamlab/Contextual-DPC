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
import gc
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D plotting in some mpl versions)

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

# Integration with central logging
from experiment_logger.logger import ExperimentLogger
topic = 'datalogger'

class CustomLogger(Logger):
    def __init__(self, logging_freq_hz, output_folder="results", num_drones=1, duration_sec=0,
                 colab=False, tracked_stats=None, logger: ExperimentLogger = logging.getLogger(__name__)
                 ):
        super().__init__(logging_freq_hz, output_folder, num_drones, duration_sec, colab)

        # tracked_stats can be None, iterable of names, or a single name
        initial = tracked_stats or []
        # keep a set for fast membership tests
        self.tracked_stats = set(initial)
        # stats holds time series lists for each tracked stat
        self.stats = {k: [] for k in self.tracked_stats}
        self.stats_events = []
        self.logger = logger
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

    # -------------------------------------------------------------------
    #  Setup
    # -------------------------------------------------------------------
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

    # -------------------------------------------------------------------
    #  Logging
    # -------------------------------------------------------------------
    def log(self, drone: int, timestamp, state, control=np.zeros(12), extra_data=None):
        super().log(drone, timestamp, state, control)
        if extra_data:
            self.stats_log(extra_data)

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
        self.logger.info("[CustomLogger] Summary deferred (will be merged and written on save()).", topic=topic)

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

    def log_prediction(self, predicted, measured, reference=None, step=None, drone=0):
        """
        Record one predicted head (x,y,z) and the measured position (x,y,z) at the same timestep.
        Also optionally record tracking error (measured vs provided reference).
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
                tref_entry = PoseEntry(drone=int(drone),
                                       step=int(step) if step is not None else None,
                                       x=rx, y=ry, z=rz)
                self.reference_positions.append(tref_entry)
                tracking_err = float(np.linalg.norm(np.array([mx, my, mz]) - np.array([rx, ry, rz])))
                self.tracking_entries.append(TrackingEntry(drone=int(drone),
                                                           step=int(step) if step is not None else None,
                                                           tracking_error=tracking_err))
            except Exception:
                self.logger.warning("[CustomLogger] reference provided but failed to parse for tracking error calculation", topic=topic)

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
        try:
            self._stats_log_file.write(json.dumps(event) + "\n")
        except Exception:
            # file write may fail but don't let it interrupt the experiment
            self.logger.exception("[CustomLogger] Failed to write to stats.log", topic=topic)

        if unknown_keys:
            warning_msg = f"[CustomLogger] Warning: Untracked stat keys provided: {unknown_keys}"
            self.logger.warning(warning_msg, topic=topic)
            print(warning_msg)


    # -------------------------------------------------------------------
    #  Saving
    # -------------------------------------------------------------------

    def _df_to_csv(self, df: pd.DataFrame, path: str):
        try:
            df.to_csv(path, index=False)
        except Exception:
            self.logger.exception(f"[CustomLogger] Failed to write CSV {path}", topic=topic)

    def _compute_prediction_errors(self, px: np.ndarray, py: np.ndarray, pz: np.ndarray,
                                   mx: np.ndarray, my: np.ndarray, mz: np.ndarray):
        err_x = px - mx
        err_y = py - my
        err_z = pz - mz
        abs_err = np.sqrt(err_x ** 2 + err_y ** 2 + err_z ** 2)
        return err_x, err_y, err_z, abs_err

    def _save_tracking_csv(self, d: int):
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
        csv_t = os.path.join(self.stats_folder, f"[LOGGER]_tracking_error_components_drone{d}.csv")
        self._df_to_csv(df_t, csv_t)
        self.logger.info(f"[CustomLogger] Wrote tracking components CSV for drone {d} to {csv_t}", topic=topic)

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

        return None

    def _save_prediction_plots_and_stats(self):
        if not self.predicted_positions or not self.measured_positions:
            self.logger.info("[CustomLogger] No prediction/measurement data to plot.", topic=topic)
            return

        drones = sorted({e.drone for e in (self.predicted_positions + self.measured_positions + self.reference_positions + self.tracking_entries)})
        for d in drones:
            preds = [e for e in self.predicted_positions if e.drone == d]
            meas = [e for e in self.measured_positions if e.drone == d]
            min_len = min(len(preds), len(meas))
            if min_len == 0:
                continue

            px = np.array([p.x for p in preds[:min_len]], dtype=float)
            py = np.array([p.y for p in preds[:min_len]], dtype=float)
            pz = np.array([p.z for p in preds[:min_len]], dtype=float)
            mx = np.array([m.x for m in meas[:min_len]], dtype=float)
            my = np.array([m.y for m in meas[:min_len]], dtype=float)
            mz = np.array([m.z for m in meas[:min_len]], dtype=float)

            csv_pm = os.path.join(self.stats_folder, f"[LOGGER]_predicted_vs_measured_drone{d}.csv")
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

            position_error = abs_err

            # plot and save
            self._plot_prediction_drone(px, py, pz, mx, my, mz, position_error, d)

            self._save_tracking_csv(d)

        self.logger.info("[CustomLogger] Per-step prediction and tracking data written; aggregation deferred to summarizer.", topic=topic)

    def _write_aggregated_summary_csv(self, final_summary):
        rows = {}

        for key, values in self.stats.items():
            if not values:
                continue
            if isinstance(values[0], dict):
                subkeys = sorted({sk for v in values for sk in v.keys()})
                for sk in subkeys:
                    arr = []
                    for v in values:
                        val = v.get(sk, None)
                        try:
                            arr.append(float(val))
                        except Exception:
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

        with open(self.stats_summary_aggregated_path, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "mean", "spread", "min", "max"])
            for k in keys_sorted:
                r = rows[k]
                writer.writerow([k, r.get("mean", ""), r.get("spread", ""), r.get("min", ""), r.get("max", "")])

        self.logger.info(f"[CustomLogger] Wrote aggregated summary CSV to {self.stats_summary_aggregated_path}", topic=topic)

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

        try:
            self._save_prediction_plots_and_stats()
        except Exception:
            self.logger.exception("[CustomLogger] Exception while generating prediction plots/stats", extra={}, topic=topic)

        final_summary = {}
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            if isinstance(last_val, dict):
                for subkey, subval in last_val.items():
                    final_summary[f"{key}.{subkey}"] = self._to_python(subval)
            else:
                final_summary[key] = self._to_python(last_val)

        if self._deferred_summary:
            deferred = {k: v for k, v in self._deferred_summary.items() if k != "timestamp"}
            final_summary.update(deferred)

        final_summary = {"timestamp": datetime.now().isoformat(), **final_summary}

        try:
            self._write_aggregated_summary_csv(final_summary)
        except Exception:
            self.logger.exception("[CustomLogger] Failed to write aggregated summary CSV", extra={}, topic=topic)

        # Print summary to stdout and to logger
        print("==== Experiment Statistics Summary ====")
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            print(f"{key}: {last_val}")
        if self._deferred_summary:
            print("Deferred summary entries (prediction/tracking):")
            for k, v in self._deferred_summary.items():
                print(f"{k}: {v}")
        print("=======================================")
        self.logger.info("==== Experiment Statistics Summary ====", topic=topic)
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            self.logger.info(f"{key}: {last_val}",topic=topic)
        if self._deferred_summary:
            for k, v in self._deferred_summary.items():
                self.logger.info(f"{k}: {v}")
        self.logger.info("=======================================", topic=topic)

    # -------------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------------
    def plot(self, pwm=False, figsize=(22, 14), dpi=150, label_fontsize=18, tick_fontsize=15, title_fontsize=26):
        self.plot_tracking(pwm=pwm, figsize=figsize, dpi=dpi, label_fontsize=label_fontsize, tick_fontsize=tick_fontsize, title_fontsize=title_fontsize)
        self.plot_trace_vs_reference_3d()

    def plot_state_window(self, ax, t, states, label, idx, drones,
                          ref_idx=None, max_timesteps=None,
                          linewidth=2.5, color_actual='#d62728', color_ref='black', style_ref='-',
                          fontdict=None):
        max_timesteps = max_timesteps or states.shape[2]
        for j in range(drones):
            ax.plot(t, states[j, idx, :max_timesteps], color=color_actual, linewidth=linewidth, label=f"drone_{j} actual")
            if ref_idx is not None:
                ref_vals = self.controls[j, ref_idx, :max_timesteps]
                ax.plot(t, ref_vals, color=color_ref, linestyle=style_ref, linewidth=linewidth/2,
                        label=f"drone_{j} ref")
        ax.set_ylabel(label, **(fontdict or {}))
        ax.tick_params(axis='both', labelsize=fontdict.get('fontsize', 14) if fontdict else 14)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(fontsize=fontdict.get('fontsize', 14) if fontdict else 14, loc='upper right', frameon=True)

    def plot_tracking(self, pwm=False, figsize=(30, 16), dpi=150, label_fontsize=18, tick_fontsize=15, title_fontsize=26):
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

        # Plotting target thrust
        try:
            axs[9, 0].plot(t, self.stats['[CTRL] target_thrust'], color='black', linestyle='-', linewidth=1.5)
            axs[9, 0].set_xlabel('target thrust', fontsize=label_fontsize)
        except:
            pass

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
        try:
            plt.savefig(os.path.join(self.OUTPUT_FOLDER, 'output_figure.png'), dpi=dpi)
        except Exception:
            self.logger.exception("[CustomLogger] Failed to save main plot", topic=topic)
        finally:
            try:
                plt.close(fig)
            except Exception:
                pass

    def plot_trace_vs_reference_3d(self):
        """
        Plot 3D traced (measured) trajectory vs 3D reference trajectory for each drone.

        IMPORTANT: read data the same way as plot() does:
         - measured (traced) positions come from self.states indices 0,1,2
         - reference positions (if present) come from self.controls indices 0,1,2
        Fallbacks:
         - if self.controls is not present or empty, attempt to use self.reference_positions list (logged via log_prediction)
         - if self.states is not present, try to use self.measured_positions list

        Saves one PNG per drone to the OUTPUT_FOLDER following the same save logic used elsewhere.
        """
        # Determine max_timesteps from timestamps (same logic used in plot())
        if not hasattr(self, "timestamps") or self.timestamps is None:
            self.logger.info("[CustomLogger] No timestamps available for 3D trace/reference plotting.", topic=topic)
            return

        try:
            max_timesteps = self.timestamps.shape[1]
        except Exception:
            self.logger.info("[CustomLogger] timestamps shape unavailable; skipping 3D trace/reference plotting.", topic=topic)
            return

        # helper to extract reference arrays from self.reference_positions fallback
        def _extract_from_reference_list(drone_idx):
            refs = [r for r in self.reference_positions if r.drone == drone_idx]
            if not refs:
                return np.array([]), np.array([]), np.array([])
            refs_sorted = sorted(refs, key=lambda e: (e.step if e.step is not None else -1))
            rx = np.array([r.x for r in refs_sorted], dtype=float)
            ry = np.array([r.y for r in refs_sorted], dtype=float)
            rz = np.array([r.z for r in refs_sorted], dtype=float)
            return rx, ry, rz

        # helper to check if an array is effectively empty or all-nan
        def _is_valid_array(a):
            return (a is not None) and (hasattr(a, "size") and a.size > 0) and (not np.all(np.isnan(a)))

        for d in range(self.NUM_DRONES):
            # Attempt to get measured (traced) series from self.states
            mx = my = mz = np.array([])
            try:
                if hasattr(self, "states") and self.states is not None:
                    mx = np.array(self.states[d, 0, :max_timesteps], dtype=float)
                    my = np.array(self.states[d, 1, :max_timesteps], dtype=float)
                    mz = np.array(self.states[d, 2, :max_timesteps], dtype=float)
            except Exception:
                mx = my = mz = np.array([])

            # Attempt to get reference series from self.controls (preferred)
            rx = ry = rz = np.array([])
            try:
                if hasattr(self, "controls") and self.controls is not None:
                    # ensure controls has at least 3 channels
                    if self.controls.shape[1] >= 3:
                        rx = np.array(self.controls[d, 0, :max_timesteps], dtype=float)
                        ry = np.array(self.controls[d, 1, :max_timesteps], dtype=float)
                        rz = np.array(self.controls[d, 2, :max_timesteps], dtype=float)
            except Exception:
                rx = ry = rz = np.array([])

            # fallback: try the logged reference_positions list if controls were not usable
            if not _is_valid_array(rx) or not _is_valid_array(ry) or not _is_valid_array(rz):
                rx_f, ry_f, rz_f = _extract_from_reference_list(d)
                if _is_valid_array(rx_f):
                    rx, ry, rz = rx_f, ry_f, rz_f

            # if measured not available from states, try measured_positions list
            if not _is_valid_array(mx) or not _is_valid_array(my) or not _is_valid_array(mz):
                meas = [m for m in self.measured_positions if m.drone == d]
                if meas:
                    meas_sorted = sorted(meas, key=lambda e: (e.step if e.step is not None else -1))
                    mx = np.array([m.x for m in meas_sorted], dtype=float)
                    my = np.array([m.y for m in meas_sorted], dtype=float)
                    mz = np.array([m.z for m in meas_sorted], dtype=float)

            # If still nothing to plot, skip this drone
            if (not _is_valid_array(mx) and not _is_valid_array(rx)):
                self.logger.info(
                    f"[CustomLogger] No measured or reference trajectory available for drone {d}; skipping.", topic=topic)
                continue

            # If lengths differ, try to align plotting length by taking the min along time dimension when both present
            # If only one present, plot it entirely.
            if _is_valid_array(mx) and _is_valid_array(rx):
                min_len = min(mx.size, rx.size)
                mx_plot, my_plot, mz_plot = mx[:min_len], my[:min_len], mz[:min_len]
                rx_plot, ry_plot, rz_plot = rx[:min_len], ry[:min_len], rz[:min_len]
            elif _is_valid_array(mx):
                mx_plot, my_plot, mz_plot = mx, my, mz
                rx_plot, ry_plot, rz_plot = np.array([]), np.array([]), np.array([])
            else:
                rx_plot, ry_plot, rz_plot = rx, ry, rz
                mx_plot, my_plot, mz_plot = np.array([]), np.array([]), np.array([])

            # Create figure and plot
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

            if _is_valid_array(mx_plot):
                ax.plot(mx_plot, my_plot, mz_plot, color='#d62728', linestyle='-', linewidth=2.0, marker='o',
                        markersize=3, label='Traced (measured)')
                # start/end markers
                ax.scatter(mx_plot[0], my_plot[0], mz_plot[0], color='green', marker='o', s=40, label='meas start')
                ax.scatter(mx_plot[-1], my_plot[-1], mz_plot[-1], color='red', marker='o', s=40, label='meas end')

            if _is_valid_array(rx_plot):
                ax.plot(rx_plot, ry_plot, rz_plot, color='black', linestyle='-', linewidth=1.0, marker='x',
                        markersize=4, label='Reference')
                ax.scatter(rx_plot[0], ry_plot[0], rz_plot[0], color='blue', marker='x', s=40, label='ref start')
                ax.scatter(rx_plot[-1], ry_plot[-1], rz_plot[-1], color='cyan', marker='x', s=40, label='ref end')

            ax.set_xlabel('X Position (m)', fontsize=12)
            ax.set_ylabel('Y Position (m)', fontsize=12)
            ax.set_zlabel('Z Position (m)', fontsize=12)
            ax.set_title(f'Drone {d}: Traced vs Reference 3D Trajectory', fontsize=14)
            ax.legend(loc='best', fontsize=10)
            ax.grid(True)

            plot_path = os.path.join(self.OUTPUT_FOLDER, f"trace_vs_ref_drone{d}.png")
            try:
                fig.savefig(plot_path)
                self.logger.info(f"[CustomLogger] Saved trace vs reference 3D plot for drone {d} to {plot_path}", topic=topic)
            except Exception:
                self.logger.exception(f"[CustomLogger] Failed to save trace vs reference 3D plot for drone {d}", topic=topic)
            finally:
                try:
                    plt.close(fig)
                except Exception:
                    pass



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
            self.logger.info(f"[CustomLogger] Saved prediction vs measured plot for drone {drone_idx} to {plot_path}", topic=topic)
        except Exception:
            self.logger.exception(f"[CustomLogger] Failed to save plot for drone {drone_idx}", topic=topic)
        finally:
            # Always close the figure to free memory
            try:
                plt.close(fig)
            except Exception:
                pass

    # ---------------- Public close to free resources ----------------
    def close(self):
        """
        Close file handles and release large in-memory data structures to avoid leaks
        when running multiple experiments in the same process.
        """
        try:
            if hasattr(self, "_stats_log_file") and not self._stats_log_file.closed:
                try:
                    self._stats_log_file.flush()
                except Exception:
                    pass
                try:
                    self._stats_log_file.close()
                except Exception:
                    pass
        except Exception:
            pass

        # Clear large lists / arrays to release memory
        try:
            self.predicted_positions = []
            self.measured_positions = []
            self.reference_positions = []
            self.tracking_entries = []
            # also clear per-stat series
            try:
                for k in list(self.stats.keys()):
                    self.stats[k] = []
            except Exception:
                self.stats = {}
            self.stats_events = []
            self._deferred_summary = None
        except Exception:
            pass

        # Close any matplotlib figures if left open
        try:
            plt.close("all")
        except Exception:
            pass

        # hint GC
        try:
            gc.collect()
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass