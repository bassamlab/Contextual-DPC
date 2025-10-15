import os
import matplotlib.pyplot as plt
import numpy as np
from gym_pybullet_drones.utils.Logger import Logger
from cycler import cycler

class CustomLogger(Logger):
    def __init__(self, logging_freq_hz, output_folder="results", num_drones=1, duration_sec=0, colab=False):
        super().__init__(logging_freq_hz, output_folder, num_drones, duration_sec, colab)
        # Still keep target_rpy/target_thrust if other code uses them,
        # but we will plot the values actually used by the simulation from self.controls.
        self.target_rpy = np.zeros((num_drones, 3, duration_sec*logging_freq_hz))
        self.target_thrust = np.zeros((num_drones, duration_sec*logging_freq_hz))

    def log(self, drone, timestamp, state, control=np.zeros(12), target_rpy=np.zeros(3), target_thrust=0.0):
        # Call parent logger (this stores timestamps, states and self.controls)
        super().log(drone, timestamp, state, control)
        current_counter = int(self.counters[drone]) - 1
        # Expand arrays if necessary (for the target arrays)
        if current_counter >= self.target_rpy.shape[2]:
            self.target_rpy = np.concatenate((self.target_rpy, np.zeros((self.NUM_DRONES, 3, 1))), axis=2)
            self.target_thrust = np.concatenate((self.target_thrust, np.zeros((self.NUM_DRONES, 1))), axis=1)
        # Log the additional values (kept for compatibility)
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
        if self.COLAB:
            plt.savefig(os.path.join('results', 'output_figure.png'), dpi=dpi)
        else:
            plt.show()