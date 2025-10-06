from experiments.base_experiment import BaseDroneExperiment
from controllers.drone.configs import drone_dpc_config
import numpy as np
from matplotlib import pyplot as plt

class ClosedLoopPrediction(BaseDroneExperiment):

    def setup_data_and_planner(self):
        """Configures extra attributes needed for prediction and comparison plots."""
        super().setup_data_and_planner()
        planner_config = drone_dpc_config()
        self.counter = 0  # Start at zero, increment as needed
        self.pred_x, self.pred_y, self.pred_z = None, None, None
        self.predicted_outputs = [[], [], []]
        self.measured_outputs = [[], [], []]
        # Initialize roll, pitch, yaw, thrust as None to avoid UnboundLocalError
        self.roll = None
        self.pitch = None
        self.yaw = None
        self.thrust = None

    def step_control(self, i, obs, action):
        DEFAULT_CONTROL_FREQ_HZ = self.cfg.experiments.control_freq_hz
        DEFAULT_PLANNER_FREQ_HZ = getattr(self.cfg, "planner_freq_hz", 25)
        num_drones = self.cfg.experiments.num_drones
        planner_config = self.planner.config

        for j in range(num_drones):
            # Always initialize these for this step
            target_rpy = np.zeros(3)
            target_thrust = 0.0

            if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
                if len(self.initial_inputs[0]) < planner_config.INITIALIZATION_HORIZON:
                    target_rpy, target_thrust = self.position_ctrl[j].computeRPYandThrust(
                        control_timestep=self.env.CTRL_TIMESTEP,
                        cur_pos=obs[j][0:3],
                        cur_quat=obs[j][3:7],
                        cur_vel=obs[j][10:13],
                        target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
                        target_rpy=self.INIT_RPYS[j, :]
                    )
                elif self.counter < planner_config.PREDICTION_HORIZON - 1 and self.roll is not None:
                    self.counter += 1
                    target_rpy = np.array([
                        self.roll[self.counter], self.pitch[self.counter], self.yaw[self.counter]
                    ])
                    target_thrust = self.thrust[self.counter]
                else:
                    # planner.plan() must return arrays for roll, pitch, yaw, thrust, pred_x, pred_y, pred_z
                    self.roll, self.pitch, self.yaw, self.thrust, self.pred_x, self.pred_y, self.pred_z = self.planner.plan(
                        self.initial_inputs, self.initial_outputs
                    )
                    target_rpy = np.array([self.roll[0], self.pitch[0], self.yaw[0]])
                    target_thrust = self.thrust[0]
                    self.counter = 0

                # Store predictions for plotting
                if self.pred_x is not None:
                    self.predicted_outputs[0].append(self.pred_x[self.counter])
                    self.predicted_outputs[1].append(self.pred_y[self.counter])
                    self.predicted_outputs[2].append(self.pred_z[self.counter])

            # Now, always safe to call computeRPM
            action[j, :] = self.attitude_ctrl[j].computeRPM(
                control_timestep=self.env.CTRL_TIMESTEP,
                cur_quat=obs[j][3:7],
                thrust=target_thrust,
                target_rpy=target_rpy,
            )
            self.wp_counters[j] = self.wp_counters[j] + 1 if self.wp_counters[j] < (self.NUM_WP - 1) else 0

            # Store initial inputs/outputs for planner
            if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
                self.initial_inputs[0].append(target_rpy[0])
                self.initial_inputs[1].append(target_rpy[1])
                self.initial_inputs[2].append(target_rpy[2])
                self.initial_inputs[3].append(target_thrust)
                self.initial_outputs[0].append(obs[j][0])
                self.initial_outputs[1].append(obs[j][1])
                self.initial_outputs[2].append(obs[j][2])
                if self.pred_x is not None:
                    self.measured_outputs[0].append(obs[j][0])
                    self.measured_outputs[1].append(obs[j][1])
                    self.measured_outputs[2].append(obs[j][2])

    #TODO creat a general plotting class and implement data augmentation
    @staticmethod
    def plot_trajectory_comparison(predicted_outputs, measured_outputs):
        pred_x, pred_y, pred_z = predicted_outputs[0], predicted_outputs[1], predicted_outputs[2]
        meas_x, meas_y, meas_z = measured_outputs[0], measured_outputs[1], measured_outputs[2]
        min_len = min(len(pred_x), len(meas_x))
        pred_x, pred_y, pred_z = pred_x[:min_len], pred_y[:min_len], pred_z[:min_len]
        meas_x, meas_y, meas_z = meas_x[:min_len], meas_y[:min_len], meas_z[:min_len]
        error_x = np.array(pred_x) - np.array(meas_x)
        error_y = np.array(pred_y) - np.array(meas_y)
        error_z = np.array(pred_z) - np.array(meas_z)
        position_error = np.sqrt(error_x ** 2 + error_y ** 2 + error_z ** 2)
        fig = plt.figure(figsize=(16, 12))
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        ax1.plot(pred_x, pred_y, pred_z, 'b--', linewidth=2, label='Predicted', marker='o', markersize=3)
        ax1.plot(meas_x, meas_y, meas_z, 'r-', linewidth=2, label='Measured', marker='s', markersize=3)
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_zlabel('Z Position')
        ax1.set_title('3D Trajectory Comparison')
        ax1.legend()
        ax1.grid(True)
        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(pred_x, pred_y, 'b--', linewidth=2, label='Predicted', marker='o', markersize=4)
        ax2.plot(meas_x, meas_y, 'r-', linewidth=2, label='Measured', marker='s', markersize=4)
        ax2.set_xlabel('X Position')
        ax2.set_ylabel('Y Position')
        ax2.set_title('XY Trajectory Comparison')
        ax2.legend()
        ax2.grid(True)
        ax2.axis('equal')
        ax3 = fig.add_subplot(2, 3, 3)
        time_steps = range(len(position_error))
        ax3.plot(time_steps, position_error, 'g-', linewidth=2, marker='d', markersize=4)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Position Error')
        ax3.set_title('Position Error Over Time')
        ax3.grid(True)
        ax4 = fig.add_subplot(2, 3, 4)
        ax4.plot(time_steps, pred_x, 'b--', linewidth=2, label='Predicted X', marker='o', markersize=3)
        ax4.plot(time_steps, meas_x, 'r-', linewidth=2, label='Measured X', marker='s', markersize=3)
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('X Position')
        ax4.set_title('X Position Comparison')
        ax4.legend()
        ax4.grid(True)
        ax5 = fig.add_subplot(2, 3, 5)
        ax5.plot(time_steps, pred_y, 'b--', linewidth=2, label='Predicted Y', marker='o', markersize=3)
        ax5.plot(time_steps, meas_y, 'r-', linewidth=2, label='Measured Y', marker='s', markersize=3)
        ax5.set_xlabel('Time Step')
        ax5.set_ylabel('Y Position')
        ax5.set_title('Y Position Comparison')
        ax5.legend()
        ax5.grid(True)
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.plot(time_steps, pred_z, 'b--', linewidth=2, label='Predicted Z', marker='o', markersize=3)
        ax6.plot(time_steps, meas_z, 'r-', linewidth=2, label='Measured Z', marker='s', markersize=3)
        ax6.set_xlabel('Time Step')
        ax6.set_ylabel('Z Position')
        ax6.set_title('Z Position Comparison')
        ax6.legend()
        ax6.grid(True)
        plt.tight_layout()
        print("Trajectory Comparison Statistics:")
        print(f"Mean position error: {np.mean(position_error):.4f}")
        print(f"Max position error: {np.max(position_error):.4f}")
        print(f"Final position error: {position_error[-1]:.4f}")
        print(f"Mean X error: {np.mean(np.abs(error_x)):.4f}")
        print(f"Mean Y error: {np.mean(np.abs(error_y)):.4f}")
        print(f"Mean Z error: {np.mean(np.abs(error_z)):.4f}")
        plt.show()