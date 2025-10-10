import os
import matplotlib.pyplot as plt
import numpy as np
from gym_pybullet_drones.utils.Logger import Logger
from cycler import cycler

class CustomLogger(Logger):
    def __init__(self, logging_freq_hz, output_folder="results", num_drones=1, duration_sec=0, colab=False):
        super().__init__(logging_freq_hz, output_folder, num_drones, duration_sec, colab)
        self.target_rpy = np.zeros((num_drones, 3, duration_sec*logging_freq_hz))
        self.target_thrust = np.zeros((num_drones, duration_sec*logging_freq_hz))

    def log(self, drone, timestamp, state, control=np.zeros(12), target_rpy=np.zeros(3), target_thrust=0.0):
        # Call parent logger
        super().log(drone, timestamp, state, control)
        current_counter = int(self.counters[drone]) - 1
        # Expand arrays if necessary
        if current_counter >= self.target_rpy.shape[2]:
            self.target_rpy = np.concatenate((self.target_rpy, np.zeros((self.NUM_DRONES, 3, 1))), axis=2)
            self.target_thrust = np.concatenate((self.target_thrust, np.zeros((self.NUM_DRONES, 1))), axis=1)
        # Log the additional values
        self.target_rpy[drone, :, current_counter] = target_rpy
        self.target_thrust[drone, current_counter] = target_thrust

    def plot_targets(self, figsize=(10, 6), dpi=150, label_fontsize=16, tick_fontsize=13, title_fontsize=22):
        t = np.arange(0, self.target_rpy.shape[2] / self.LOGGING_FREQ_HZ, 1 / self.LOGGING_FREQ_HZ)
        fig, axs = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
        fontdict = {'fontsize': label_fontsize, 'fontweight': 'bold'}
        # Use distinct colors for R, P, Y
        rpy_colors = ['#d62728', '#1f77b4', '#2ca02c']  # red, blue, green
        drone_colors = ['m', 'c', 'y', 'k']  # for thrust, one per drone

        # Plot target RPY
        for drone in range(self.NUM_DRONES):
            axs[0].plot(t, self.target_rpy[drone, 0, :], color=rpy_colors[0], linestyle='-', label=f"roll d{drone}")
            axs[0].plot(t, self.target_rpy[drone, 1, :], color=rpy_colors[1], linestyle='-', label=f"pitch d{drone}")
            axs[0].plot(t, self.target_rpy[drone, 2, :], color=rpy_colors[2], linestyle='-', label=f"yaw d{drone}")
        axs[0].set_ylabel("Target RPY (rad)", **fontdict)
        axs[0].set_xlabel("Time (s)", **fontdict)
        axs[0].tick_params(axis='both', labelsize=tick_fontsize)
        axs[0].grid(True, linestyle=':')
        axs[0].legend(fontsize=label_fontsize, loc='upper right')

        # Plot target thrust
        for drone in range(self.NUM_DRONES):
            axs[1].plot(t, self.target_thrust[drone, :], color=drone_colors[drone % len(drone_colors)],
                        label=f"thrust d{drone}")
        axs[1].set_ylabel("Target Thrust", **fontdict)
        axs[1].set_xlabel("Time (s)", **fontdict)
        axs[1].tick_params(axis='both', labelsize=tick_fontsize)
        axs[1].grid(True, linestyle=':')
        axs[1].legend(fontsize=label_fontsize, loc='upper right')

        fig.suptitle("Target RPY and Thrust Logs", fontsize=title_fontsize)
        fig.tight_layout()
        if self.COLAB:
            plt.savefig(os.path.join(self.OUTPUT_FOLDER, 'output_targets.png'), dpi=dpi)
        else:
            plt.show()

    def plot_state_window(self, ax, t, states, label, idx, drones, reference_paths=None, reference_path_freq=None, ref_dim=None, linewidth=2.5, color_actual='#d62728', color_ref='black', style_ref='--', fontdict=None):
        """
        Plots a single window for actual and reference states.
        - ax: subplot axis
        - t: time array
        - states: shape (NUM_DRONES, num_states, num_timesteps)
        - label: axis label
        - idx: index in states (for actual)
        - drones: number of drones
        - reference_paths: list of np.ndarray (NUM_WP, 3), one per drone
        - reference_path_freq: int, sampling freq for reference
        - ref_dim: 0/x, 1/y, 2/z, for reference
        """
        for j in range(drones):
            ax.plot(t, states[j, idx, :], color=color_actual, linewidth=linewidth, label=f"drone_{j} actual")
            if reference_paths is not None and ref_dim is not None and len(reference_paths) > j:
                ref_path = reference_paths[j]
                if ref_path.shape[1] >= 3:
                    ref_num_points = ref_path.shape[0]
                    freq = reference_path_freq if reference_path_freq is not None else int(1/(t[1]-t[0]))
                    tref = np.arange(0, ref_num_points/freq, 1/freq)
                    if tref[-1] < t[-1]:
                        num_loops = int(np.ceil(t[-1] / tref[-1]))
                        ref_vals = np.tile(ref_path[:, ref_dim], num_loops)[:len(t)]
                        ax.plot(t, ref_vals, color=color_ref, linestyle=style_ref, linewidth=linewidth, label=f"drone_{j} ref")
                    else:
                        ax.plot(tref, ref_path[:, ref_dim], color=color_ref, linestyle=style_ref, linewidth=linewidth, label=f"drone_{j} ref")
        ax.set_ylabel(label, **(fontdict or {}))
        ax.tick_params(axis='both', labelsize=fontdict.get('fontsize', 14) if fontdict else 14)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(fontsize=fontdict.get('fontsize', 14) if fontdict else 14, loc='upper right', frameon=True)

    def plot(self, pwm=False, figsize=(22, 14), dpi=150, label_fontsize=18, tick_fontsize=15, title_fontsize=26, reference_paths=None, reference_path_freq=None):
        plt.rc('axes', prop_cycle=(cycler('color', ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e']) +
                                   cycler('linestyle', ['-', '--', ':', '-.'])))
        fig, axs = plt.subplots(10, 2, figsize=figsize, dpi=dpi)
        t = np.arange(0, self.timestamps.shape[1]/self.LOGGING_FREQ_HZ, 1/self.LOGGING_FREQ_HZ)
        fontdict = {'fontsize': label_fontsize, 'fontweight': 'bold'}

        # Left column
        self.plot_state_window(axs[0,0], t, self.states, 'x (m)', 0, self.NUM_DRONES, reference_paths, reference_path_freq, ref_dim=0, fontdict=fontdict)
        self.plot_state_window(axs[1,0], t, self.states, 'y (m)', 1, self.NUM_DRONES, reference_paths, reference_path_freq, ref_dim=1, fontdict=fontdict)
        self.plot_state_window(axs[2,0], t, self.states, 'z (m)', 2, self.NUM_DRONES, reference_paths, reference_path_freq, ref_dim=2, fontdict=fontdict)
        self.plot_state_window(axs[3,0], t, self.states, 'r (rad)', 6, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[4,0], t, self.states, 'p (rad)', 7, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[5,0], t, self.states, 'y (rad)', 8, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[6,0], t, self.states, 'wx', 9, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[7,0], t, self.states, 'wy', 10, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[8,0], t, self.states, 'wz', 11, self.NUM_DRONES, fontdict=fontdict)
        axs[9,0].plot(t, t, color='#d62728', linewidth=2.0, label="time")
        axs[9,0].set_ylabel('time', **fontdict)
        axs[9,0].tick_params(axis='both', labelsize=tick_fontsize)
        axs[9,0].grid(True, linestyle=':', alpha=0.7)
        axs[9,0].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # Right column
        self.plot_state_window(axs[0,1], t, self.states, 'vx (m/s)', 3, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[1,1], t, self.states, 'vy (m/s)', 4, self.NUM_DRONES, fontdict=fontdict)
        self.plot_state_window(axs[2,1], t, self.states, 'vz (m/s)', 5, self.NUM_DRONES, fontdict=fontdict)

        # rdot, pdot, ydot
        for i, (label, idx) in enumerate([('rdot (rad/s)', 6), ('pdot (rad/s)', 7), ('ydot (rad/s)', 8)]):
            row = 3+i
            for j in range(self.NUM_DRONES):
                if label == 'rdot (rad/s)':
                    data = np.hstack([0, (self.states[j, 6, 1:] - self.states[j, 6, 0:-1]) * self.LOGGING_FREQ_HZ])
                elif label == 'pdot (rad/s)':
                    data = np.hstack([0, (self.states[j, 7, 1:] - self.states[j, 7, 0:-1]) * self.LOGGING_FREQ_HZ])
                elif label == 'ydot (rad/s)':
                    data = np.hstack([0, (self.states[j, 8, 1:] - self.states[j, 8, 0:-1]) * self.LOGGING_FREQ_HZ])
                axs[row,1].plot(t, data, color='#d62728', linewidth=2.0, label=f"drone_{j}")
            axs[row,1].set_ylabel(label, **fontdict)
            axs[row,1].tick_params(axis='both', labelsize=tick_fontsize)
            axs[row,1].grid(True, linestyle=':', alpha=0.7)
            axs[row,1].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # RPM/PWM
        for i, (lbl, idx) in enumerate(zip(['RPM0', 'RPM1', 'RPM2', 'RPM3'], [12,13,14,15])):
            row = 6+i
            for j in range(self.NUM_DRONES):
                if pwm and j > 0:
                    data = (self.states[j, idx, :] - 4070.3) / 0.2685
                    axs[row,1].plot(t, data, color='#d62728', linewidth=2.0, label=f"drone_{j}")
                else:
                    axs[row,1].plot(t, self.states[j, idx, :], color='#d62728', linewidth=2.0, label=f"drone_{j}")
            axs[row,1].set_ylabel(lbl if not pwm else lbl.replace('RPM', 'PWM'), **fontdict)
            axs[row,1].tick_params(axis='both', labelsize=tick_fontsize)
            axs[row,1].grid(True, linestyle=':', alpha=0.7)
            axs[row,1].legend(fontsize=label_fontsize, loc='upper right', frameon=True)

        # Only bottom axes get xlabel
        for col in [0, 1]:
            axs[9, col].set_xlabel('time (s)', fontsize=label_fontsize)

        fig.suptitle("Drone Simulation Logs (with Reference Path)", fontsize=title_fontsize)
        fig.subplots_adjust(left=0.06, bottom=0.05, right=0.99, top=0.97, wspace=0.15, hspace=0.18)
        if self.COLAB: 
            plt.savefig(os.path.join('results', 'output_figure.png'), dpi=dpi)
        else:
            plt.show()