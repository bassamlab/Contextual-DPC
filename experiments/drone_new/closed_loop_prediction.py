import copy
import logging
import os
from collections import deque
from experiments.base_experiment import BaseDroneExperiment
import numpy as np
from matplotlib import pyplot as plt

# import DroneDPC explicitly since the experiment will create the planner and pass logger into it
from controllers.drone.drone_dpc import DroneDPC

logger = logging.getLogger(__name__)


class ClosedLoopPrediction(BaseDroneExperiment):
    name = "closed_loop_prediction"

    def setup_data_and_planner(self):
        super().setup_data_and_planner()

        self.counter = self.cfg.controller.prediction_horizon
        self.pred_x, self.pred_y, self.pred_z = None, None, None
        self.predicted_outputs = [[], [], []]
        self.measured_outputs = [[], [], []]
        self.roll = None
        self.pitch = None
        self.yaw = None
        self.thrust = None
        self.controller_mode_log = []

        if self.data is not None:
            self.planner = DroneDPC(self.data, self.cfg, logger=self.log, data_logger=self.data_logger)
            self.initial_outputs = [deque(maxlen=self.cfg.controller.initialization_horizon) for _ in range(self.planner.output_dim)]
            if not self.initial_inputs:
                self.initial_inputs = [deque(maxlen=self.cfg.controller.initialization_horizon) for _ in range(self.cfg.controller.num_inputs)]
            self.log.info("Planner created", extra={"planner": "DroneDPC", "output_dim": getattr(self.planner, "output_dim", None)})
        else:
            self.log.warning("No training data found; planner not created for this run")

    def main_step_control(self, i: int, j: int, obs, action: np.ndarray):
        if len(self.initial_inputs[0]) < self.cfg.controller.initialization_horizon:
            self.controller_mode_log.append("PositionController")
            self.log.debug("Using PositionController (initialization)", extra={"t": i, "drone": j})
            target_rpy, target_thrust = self.position_ctrl[j].computeRPYandThrust(
                control_timestep=self.env.CTRL_TIMESTEP,
                cur_pos=obs[j][0:3],
                cur_quat=obs[j][3:7],
                cur_vel=obs[j][10:13],
                target_pos=self.TARGET_POS[j][self.wp_counters[j]],
                target_rpy=self.INIT_RPYS[j, :],
            )
        elif self.counter < self.cfg.controller.prediction_horizon - 1 and self.roll is not None:
            self.controller_mode_log.append("DeePC_PredictionSequence")
            self.counter += 1
            self.log.debug("Following DeePC prediction sequence", extra={"t": i, "drone": j, "counter": self.counter})
            target_rpy = np.array([self.roll[self.counter], self.pitch[self.counter], self.yaw[self.counter]])
            target_thrust = self.thrust[self.counter]
        else:
            self.controller_mode_log.append("DeePC_PlanCall")
            self.log.info("Calling planner.plan()", extra={"t": i, "drone": j})
            inputs_array = deques_to_padded_array(self.initial_inputs)
            outputs_array = deques_to_padded_array(self.initial_outputs)
            reference_traj = get_reference_horizon_segment(
                global_path=copy.deepcopy(self.TARGET_POS[j]),
                start_idx=self.wp_counters[j],
                horizon=self.cfg.controller.prediction_horizon,
                num_outputs=(self.cfg.controller.num_outputs),
            )
            try:
                # Pass sim_step (i) and sim_time to planner.plan so logs contain them
                sim_time = i / self.env.CTRL_FREQ if getattr(self, "env", None) and getattr(self.env, "CTRL_FREQ", None) else None
                self.roll, self.pitch, self.yaw, self.thrust, self.pred_x, self.pred_y, self.pred_z = self.planner.plan(
                    initial_inputs=inputs_array,
                    initial_outputs=outputs_array,
                    reference_trajectory=reference_traj,
                    sim_step=i,
                    sim_time=sim_time,
                )
            except Exception:
                #TODO, fix the fact that this will catch any excpetion and set the input output to zero
                self.log.exception("Planner.plan() raised an exception", extra={"t": i, "drone": j})
                self.roll = np.zeros(self.cfg.controller.prediction_horizon)
                self.pitch = np.zeros(self.cfg.controller.prediction_horizon)
                self.yaw = np.zeros(self.cfg.controller.prediction_horizon)
                self.thrust = np.zeros(self.cfg.controller.prediction_horizon)
                self.pred_x = self.pred_y = self.pred_z = np.zeros(self.cfg.controller.prediction_horizon)

            target_rpy = np.array([self.roll[0], self.pitch[0], self.yaw[0]])
            target_thrust = self.thrust[0]
            self.counter = 0

        if self.pred_x is not None:
            self.predicted_outputs[0].append(self.pred_x[self.counter])
            self.predicted_outputs[1].append(self.pred_y[self.counter])
            self.predicted_outputs[2].append(self.pred_z[self.counter])
            self.log.debug("Stored prediction head", extra={"t": i, "drone": j, "pred_x": float(self.pred_x[self.counter]) if hasattr(self.pred_x, "__len__") else None})

        return target_rpy, target_thrust

    def post_step_control(self, i: int, j: int, obs, action) -> None:
        super().post_step_control(i, j, obs, action)
        if i % self.control_step_interval == 0:
            if self.pred_x is not None:
                # saving data for post analysis
                self.measured_outputs[0].append(obs[j][0])
                self.measured_outputs[1].append(obs[j][1])
                self.measured_outputs[2].append(obs[j][2])
                self.log.debug("Appended measured outputs", extra={"t": i, "drone": j})

    def end_experiment(self):
        self.log.info("Experiment finishing: plotting and saving", extra={"len_modes": len(self.controller_mode_log)})
        #self.plot_controller_modes()
        self.plot_trajectory_comparison(self.predicted_outputs, self.measured_outputs, output_folder=self.output_folder)

        #super closes and saves the loggers
        super().end_experiment()

    def plot_controller_modes(self):
        import matplotlib.pyplot as plt
        mode_map = {"PositionController": 0, "DeePC_PredictionSequence": 1, "DeePC_PlanCall": 2}
        mode_nums = [mode_map[m] for m in self.controller_mode_log]
        plt.figure(figsize=(10, 2))
        plt.plot(mode_nums, drawstyle="steps-post")
        plt.yticks([0, 1, 2], ["PositionController", "DeePC_PredictionSequence", "DeePC_PlanCall"])
        plt.xlabel("Timestep")
        plt.title("Controller Mode Over Time")
        plt.tight_layout()
        plt.show()

    #Todo centralize this data logging into the custom logger
    def plot_trajectory_comparison(self, predicted_outputs, measured_outputs, output_folder):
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
        stats = {
            "mean_position_error": float(np.mean(position_error)),
            "max_position_error": float(np.max(position_error)),
            "final_position_error": float(position_error[-1]),
            "mean_x_error": float(np.mean(np.abs(error_x))),
            "mean_y_error": float(np.mean(np.abs(error_y))),
            "mean_z_error": float(np.mean(np.abs(error_z))),
        }
        # print result to console
        print("Trajectory Comparison Statistics:") #todo add some verbose level to this
        print(f"Mean position error: {stats['mean_position_error']:.4f}")
        print(f"Max position error: {stats['max_position_error']:.4f}")
        print(f"Final position error: {stats['final_position_error']:.4f}")
        print(f"Mean X error: {stats['mean_x_error']:.4f}")
        print(f"Mean Y error: {stats['mean_y_error']:.4f}")
        print(f"Mean Z error: {stats['mean_z_error']:.4f}")

        self.data_logger.log_summary(stats, write_now=False)
        if True:
            plt.savefig(os.path.join(output_folder, '3D trajectoryPlot.png'))
        else:
            plt.show()




def get_reference_horizon_segment(global_path: np.ndarray, start_idx: int, horizon: int,
                                  num_outputs: int) -> np.ndarray:
    """
    Returns a reference trajectory segment of shape (num_outputs, horizon) for DeePC.

    Args:
        global_path (np.ndarray): Array of waypoints, shape (N, 3) or (N, num_outputs).
        start_idx (int): Current index in the global path.
        horizon (int): Number of steps in the prediction horizon.
        num_outputs (int): Number of outputs expected by the controller (e.g., 3 for x, y, z).

    Returns:
        np.ndarray: Reference trajectory, shape (num_outputs, horizon).
    """
    # Slice the path for the next horizon steps
    ref_points = global_path[start_idx: start_idx + horizon, :]
    # Pad at the end if not enough points
    if ref_points.shape[0] < horizon:
        last = ref_points[-1]
        pad = np.tile(last, (horizon - ref_points.shape[0], 1))
        ref_points = np.vstack([ref_points, pad])
    # Transpose to (num_outputs, horizon)
    reference_traj = ref_points.T
    # Pad rows if needed
    if reference_traj.shape[0] < num_outputs:
        pad_rows = np.zeros((num_outputs - reference_traj.shape[0], horizon))
        reference_traj = np.vstack([reference_traj, pad_rows])
    return reference_traj


def deques_to_padded_array(deques, pad_value=0.0):
    # Find the intended length (horizon) from non-empty deques, or set explicitly
    horizon = max((len(dq) for dq in deques), default=0)
    if horizon == 0:
        # fallback: use your config value, e.g., INITIALIZATION_HORIZON
        horizon = 3  # Set as needed

    # Pad each deque/list to the same length
    out = []
    for dq in deques:
        lst = list(dq)
        # Pad at the front (older values first) so newest values at the end
        if len(lst) < horizon:
            lst = ([pad_value] * (horizon - len(lst))) + lst
        out.append(lst)
    return np.array(out)