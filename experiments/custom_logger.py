import os
import logging
import matplotlib.pyplot as plt
import numpy as np
from gym_pybullet_drones.utils.Logger import Logger
from cycler import cycler
import csv
import json
from datetime import datetime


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
        self.stats_log_path = os.path.join(self.stats_folder, "stats.log")
        self.stats_csv_path = os.path.join(self.stats_folder, "stats-summary.csv")
        self._stats_log_file = open(self.stats_log_path, "a", encoding="utf-8", buffering=1)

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
            return val.item()
        return val

    def add_tracked_stat(self, name):
        """
        Register a new tracking variable name.

        - Accepts a single string or an iterable of strings.
        - Raises a KeyError (exception) if any provided name already exists (either in tracked_stats or stats).
          This will stop execution unless caught by the caller.
        - On success, the new key(s) are added to self.tracked_stats and an empty list is created in self.stats.
        """
        # allow passing an iterable of names
        if name is None:
            raise ValueError("name cannot be None")

        if isinstance(name, (list, tuple, set)):
            # add each one individually so duplicates raise clearly
            for n in name:
                self.add_tracked_stat(n)
            return

        if not isinstance(name, str):
            raise TypeError(f"Tracked stat name must be a string, got {type(name)}")

        if name in self.tracked_stats or name in self.stats:
            # Stop the program by raising an exception as requested
            raise KeyError(f"Tracked stat '{name}' already exists. Aborting to avoid duplicate keys.")

        # register new stat
        self.tracked_stats.add(name)
        self.stats[name] = []

    def add_tracked_stats(self, names):
        """
        Convenience wrapper to add multiple tracked stat names at once.
        Will raise if any name already exists.
        """
        if not hasattr(names, '__iter__') or isinstance(names, str):
            raise TypeError("add_tracked_stats expects an iterable of strings")
        for n in names:
            self.add_tracked_stat(n)

    def stats_log(self, data_dict=None):
        """
        Log a dictionary of stats. Keys that are registered in self.tracked_stats are appended to
        their time-series lists; unknown keys are emitted as a warning.

        Note: data_dict default changed to None to avoid mutable default argument.
        """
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

        event = {k: self._to_python(v) for k, v in event.items()}
        self.stats_events.append(event)
        self._stats_log_file.write(json.dumps(event) + "\n")
        if unknown_keys:
            warning_msg = f"[CustomLogger] Warning: Untracked stat keys provided: {unknown_keys}"
            self.logger.warning(warning_msg)
            print(warning_msg)

    def save(self):
        super().save()
        self.save_stats()
        self._stats_log_file.close()

    def save_as_csv(self, comment: str = ""):
        super().save_as_csv()
        self.save_stats()

    def plot_state_window(self, ax, t, states, label, idx, drones,
                          ref_idx=None, max_timesteps=None,
                          linewidth=2.5, color_actual='#d62728', color_ref='black', style_ref='--',
                          fontdict=None):
        """
        Plot actual state and (optionally) reference/control values stored in self.controls.

        Parameters:
        - ax: matplotlib axis
        - t: time vector
        - states: states array (NUM_DRONES x state_dim x timesteps)
        - label: y-axis label
        - idx: index in states to plot (e.g., 0 for x, 6 for roll)
        - drones: number of drones to plot
        - ref_idx: if not None, index in self.controls corresponding to the reference/control
                   to plot alongside the actual state (e.g., 0 for pos_x, 6 for roll)
        - max_timesteps: how many timesteps from the logs to consider (len(t) usually)
        """
        max_timesteps = max_timesteps or states.shape[2]
        for j in range(drones):
            ax.plot(t, states[j, idx, :max_timesteps], color=color_actual, linewidth=linewidth, label=f"drone_{j} actual")
            # Plot the control/reference stored in self.controls if requested
            if ref_idx is not None:
                # Ensure controls array is large enough; if shorter, pad with last value
                ref_vals = self.controls[j, ref_idx, :max_timesteps]
                ax.plot(t, ref_vals, color=color_ref, linestyle=style_ref, linewidth=linewidth,
                        label=f"drone_{j} ref")
        ax.set_ylabel(label, **(fontdict or {}))
        ax.tick_params(axis='both', labelsize=fontdict.get('fontsize', 14) if fontdict else 14)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(fontsize=fontdict.get('fontsize', 14) if fontdict else 14, loc='upper right', frameon=True)

    def save_stats(self):
        # Save time series for each stat
        for key, values in self.stats.items():
            # If values are dicts, flatten keys for CSV header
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
                # Scalar or string values
                csvfile = os.path.join(self.stats_folder, f"{key}-timeseries.csv")
                with open(csvfile, "w", newline='', encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["step", key])
                    for i, v in enumerate(values):
                        writer.writerow([i, v])
        # Save summary (last value per stat, flattened if dict)
        with open(self.stats_csv_path, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            flat_header = []
            flat_row = []
            for key, values in self.stats.items():
                last_val = values[-1] if values else None
                if isinstance(last_val, dict):
                    for subkey, subval in last_val.items():
                        flat_header.append(f"{key}.{subkey}")
                        flat_row.append(subval)
                else:
                    flat_header.append(key)
                    flat_row.append(last_val)
            writer.writerow(flat_header)
            writer.writerow(flat_row)
        # Print summary
        print("==== Experiment Statistics Summary ====")
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            print(f"{key}: {last_val}")
        print("=======================================")
        self.logger.info("==== Experiment Statistics Summary ====")
        for key, values in self.stats.items():
            last_val = values[-1] if values else None
            self.logger.info(f"{key}: {last_val}")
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