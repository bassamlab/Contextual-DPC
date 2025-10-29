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
        self.roll = None
        self.pitch = None
        self.yaw = None
        self.thrust = None
        self.controller_mode_log = []

        self._last_prediction = {}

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
            # record the predicted head for this drone so post_step_control can log it against the measured obs
            pred_triplet = (
                float(self.pred_x[self.counter]) if hasattr(self.pred_x, "__len__") else None,
                float(self.pred_y[self.counter]) if hasattr(self.pred_y, "__len__") else None,
                float(self.pred_z[self.counter]) if hasattr(self.pred_z, "__len__") else None,
            )
            self._last_prediction[j] = pred_triplet
            self.log.debug("Stored prediction head", extra={"t": i, "drone": j, "pred_x": pred_triplet[0]})

        return target_rpy, target_thrust

    def post_step_control(self, i: int, j: int, obs, action) -> None:
        super().post_step_control(i, j, obs, action)
        if i % self.control_step_interval == 0:
            if self.pred_x is not None:
                # logging measured and predicted values to data_logger (CustomLogger)
                measured = (float(obs[j][0]), float(obs[j][1]), float(obs[j][2]))
                pred = self._last_prediction.get(j, None)
                # compute current reference (target waypoint) for tracking error logging
                try:
                    reference_pos = tuple(map(float, self.TARGET_POS[j][self.wp_counters[j]]))
                except Exception:
                    reference_pos = None

                if pred is not None:
                    # delegate storing / plotting / stats to the data_logger
                    try:
                        # data_logger API: log_prediction(predicted, measured, reference=None, step=None, drone=0)
                        self.data_logger.log_prediction(predicted=pred, measured=measured, reference=reference_pos, step=i, drone=j)
                    except Exception:
                        # avoid failing experiment when logger fails; still record locally as fallback
                        self.log.exception("data_logger.log_prediction() failed", extra={"t": i, "drone": j})
                self.log.debug("Logged measured outputs (to data_logger)", extra={"t": i, "drone": j})

    def end_experiment(self):
        self.log.info("Experiment finishing: plotting and saving", extra={"len_modes": len(self.controller_mode_log)})
        # delegate plotting/saving of predicted vs measured to the data_logger
        try:
            # Save and produce prediction vs measured plots/stats in logger
            self.data_logger.save_stats()
        except Exception:
            self.log.exception("data_logger.save_stats() raised", extra={})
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


def get_reference_horizon_segment(global_path: np.ndarray, start_idx: int, horizon: int,
                                  num_outputs: int) -> np.ndarray:
    """
    Returns a reference trajectory segment of shape (num_outputs, horizon) for DeePC.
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