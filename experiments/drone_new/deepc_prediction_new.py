from experiments.base_experiment import BaseDroneExperiment
from math import floor
import os
import numpy as np
import json

from controllers.data_processing import make_input_output_matrices, make_control_affine_input_output_matrices

from controllers.drone.drone_dpc import DroneDPC

class DeePCprediction(BaseDroneExperiment):
    """only reuses
    - setup_logger
    - setup_data_and_planner

    - end_experiment
    """
    name = 'DPC_path_prediction'

    def __init__(self, cfg, preloaded_data=None):
        super().__init__(cfg, preloaded_data)
        self.ctrl = self.cfg.controller
        self.test_input_matrix = []
        self.test_output_matrix = []


    def run(self):
        if self.ctrl.path_sampling.clip_lower >= self.ctrl.path_sampling.clip_upper:
            print('Invalid sweep, skipping')
            return #do not perform this sweep
        self.setup_logger()
        self.setup_data_and_planner()
        self.split_data()
        print('init dronedpc')
        self.planner = DroneDPC(self.train_raw, self.cfg, logger=self.log, data_logger=self.data_logger)
        self.save_training_matrices()
        self.setup_test_matrices()
        # register metrics time-series container in the data logger
        self.data_logger.add_tracked_stats(['[PRED_EXP] metrics'])
        pred, meas, input, outputs, indices, examples_for_plot, per_step_maes, per_step_debug = self.main_loop()
        if getattr(self.cfg.controller, "debug_plot_mae", False):
            self.debug_plot_mae(per_step_maes,per_step_debug)
        self.post_processing(pred, meas, input, outputs, indices)
        # let data_logger generate prediction plots / csvs and write aggregated stats
        self.data_logger.save_stats() # only save custom logging and not

    def split_data(self):
        """splits data into training and test data """
        if self.verbose:
            print("[INFO] Splitting data into training and test sets... ")
        ctrl = self.cfg.controller
        init_h = int(ctrl.initialization_horizon)
        pred_h = int(ctrl.prediction_horizon)
        N = self.data.shape[0]  # check length of the path
        self.train_len = int(floor(N * self.cfg.experiments.train_frac))
        if N - self.train_len < (init_h + pred_h):
            raise ValueError("Not enough test data after splitting: reduce train_frac or add more data")

        test_len = min(N - self.train_len - init_h, self.cfg.experiments.max_test_points)  # setting an upper bound to the data in the test set
        self.train_raw = self.data[:self.train_len, :]
        self.test_raw = self.data[self.train_len:self.train_len + test_len, :]  # include overlap so we can build the first initial window

    def save_training_matrices(self):
        # Save training matrices (these are the processed matrices used by the planner)
        if self.verbose:
            print("[INFO] Saving training matrices to disk... ")
        training_input_matrix = self.planner.full_input_matrix
        training_output_matrix = self.planner.full_output_matrix
        np.save(os.path.join(self.output_folder, "training_input_matrix.npy"), training_input_matrix)
        np.save(os.path.join(self.output_folder, "training_output_matrix.npy"), training_output_matrix)

        # If normalization was enabled inside planner, save normalization stats
        if getattr(self.cfg.controller, "normalization", False):
            try:
                np.savez(
                    os.path.join(self.output_folder, "normalization_stats.npz"),
                    input_mean=self.planner.input_mean,
                    input_std=self.planner.input_std,
                    output_mean=self.planner.output_mean,
                    output_std=self.planner.output_std,
                )
            except Exception:
                # ignore if attributes not present
                pass

    def setup_test_matrices(self):
        if self.verbose:
            print("[INFO] Setting up test matrices for prediction... ")
        init_h = int(self.cfg.controller.initialization_horizon)
        pred_h = int(self.cfg.controller.prediction_horizon)
        num_inputs = int(self.cfg.controller.num_inputs)
        # Build test matrices using the project's helper so shapes match expected DPC format.
        # If control-affine, use affine version to match planner expectations.
        if self.cfg.controller.control_affine:
            self.test_input_matrix, self.test_output_matrix = (
                make_control_affine_input_output_matrices(self.test_raw, init_h, pred_h, num_inputs, ))
        else:
            self.test_input_matrix, self.test_output_matrix = make_input_output_matrices(self.test_raw, init_h, pred_h, num_inputs)

    def main_loop(self):
        if self.verbose:
            print("[INFO] starting main loop ")
        init_h = int(self.ctrl.initialization_horizon)
        pred_h = int(self.ctrl.prediction_horizon)
        num_inputs = int(self.ctrl.num_inputs)
        num_outputs = int(self.ctrl.num_outputs)

        # Slide through test_raw contiguous windows and generate predictions
        test_start_row = self.ctrl.initialization_horizon  # relative to test_raw (we included overlap)
        test_end_row = self.test_raw.shape[0] - self.ctrl.initialization_horizon + 1

        #creating empty tracking variables
        predicted_list = []
        measured_list = []
        init_inputs_list = []
        init_outputs_list = []
        indices = []
        examples_for_plot = []
        per_step_maes = []
        per_step_debug = []

        for t_rel in range(test_start_row, test_end_row, self.cfg.experiments.sample_step):
            init_window = self.test_raw[t_rel - init_h:t_rel, :]  # shape (init_h, features)
            future_window = self.test_raw[t_rel:t_rel + pred_h, :]  # shape (pred_h, features)

            # Build initial inputs & outputs (raw)
            initial_inputs = init_window[:, :num_inputs].T.copy()  # (num_inputs, init_h)
            initial_outputs_raw = init_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, init_h)

            # For control-affine planners, DroneDPC expects initial_outputs to include inputs
            if self.ctrl.control_affine:
                # Ensure shapes match: both have second axis init_h
                if initial_inputs.shape[1] != initial_outputs_raw.shape[1]:
                    raise RuntimeError("Initialization horizon mismatch between inputs and outputs")
                initial_outputs = np.vstack([initial_outputs_raw, initial_inputs])  # (num_outputs+num_inputs, init_h)
            else:
                initial_outputs = initial_outputs_raw  # (num_outputs, init_h)

            # reference trajectory: only state outputs are provided (num_outputs x pred_h)
            reference_traj = future_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, pred_h)

            try:
                roll, pitch, yaw, thrust, x_pred, y_pred, z_pred = self.planner.plan(
                    initial_inputs=initial_inputs,
                    initial_outputs=initial_outputs,
                    reference_trajectory=reference_traj,
                )
            except Exception as e:
                # skip failures but log the index and the exception
                print(f"planner.plan() failed at test index {t_rel} with exception: {e}")
                continue

            # Assemble predicted output matrix (num_outputs, pred_h).
            # Planner returns x,y,z as arrays; for control_affine these are still position rows.
            preds = np.vstack([x_pred, y_pred, z_pred])[:num_outputs, :]
            trues = future_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, pred_h)

            # compute the global start index for these predictions (map to original data)
            global_start = t_rel + (self.train_len - init_h)

            predicted_list.append(preds)
            measured_list.append(trues)
            init_inputs_list.append(initial_inputs)
            init_outputs_list.append(initial_outputs)
            # map to original-data row index of prediction start
            indices.append(global_start)

            # Log per-step predicted vs measured to the data logger so it can produce plots and per-step CSVs
            # Use data_logger.log_prediction if available. Log each timestep in the prediction horizon.
            try:
                if hasattr(self, "data_logger") and hasattr(self.data_logger, "log_prediction"):
                    # we expect num_outputs >= 3 (x,y,z). If more/less, take the first 3 or pad/truncate accordingly.
                    for k in range(preds.shape[1]):
                        # predicted column and measured column for step k
                        pred_k = preds[:, k]
                        meas_k = trues[:, k]
                        # reference (if available) - reference_traj has same shape as trues
                        ref_k = reference_traj[:, k] if reference_traj is not None else None
                        # step index in original data space
                        step_idx = int(global_start + k)
                        # ensure sequences are length 3 for logger (it converts to float)
                        def _to_triplet(arr):
                            arr = np.asarray(arr, dtype=float)
                            if arr.size >= 3:
                                return arr[:3]
                            elif arr.size == 2:
                                return [float(arr[0]), float(arr[1]), 0.0]
                            elif arr.size == 1:
                                return [float(arr[0]), 0.0, 0.0]
                            else:
                                return [0.0, 0.0, 0.0]
                        p_trip = _to_triplet(pred_k)
                        m_trip = _to_triplet(meas_k)
                        r_trip = _to_triplet(ref_k) if ref_k is not None else None
                        # drone index is 0 here (single-drone experiment); change if multi-drone support is needed
                        self.data_logger.log_prediction(predicted=p_trip, measured=m_trip, reference=r_trip, step=step_idx, drone=0)
            except Exception as e:
                # don't let logging failures stop the experiment; print a warning
                print(f"[DeePCprediction] Warning: failed to log predictions to data_logger at start {global_start}: {e}")

            #computing results (kept for backward-compatible metrics logging)
            err = preds - trues
            rmse_per_axis = np.mean(err**2, axis=1)
            mae_per_axis = np.mean(np.abs(err), axis=1)

            metrics = {
                "[PRED_EXP] rmse": np.mean(rmse_per_axis),
                "[PRED_EXP] rmse_x": rmse_per_axis[0],
                "[PRED_EXP] rmse_y": rmse_per_axis[1],
                "[PRED_EXP] rmse_z": rmse_per_axis[2],
                "[PRED_EXP] mae": np.mean(mae_per_axis),
                "[PRED_EXP] mae_x": mae_per_axis[0],
                "[PRED_EXP] mae_y": mae_per_axis[1],
                "[PRED_EXP] mae_z": mae_per_axis[2],
            }

            per_step_maes.append(np.mean(mae_per_axis))
            per_step_debug.append({
                "t_rel": t_rel,
                "initial_inputs": initial_inputs.copy(),
                "initial_outputs": initial_outputs.copy(),
                "reference_traj": reference_traj.copy(),
                "preds": preds.copy(),
                "trues": trues.copy(),
            })
            self.data_logger.stats_log({'[PRED_EXP] metrics': metrics})

        return predicted_list, measured_list, init_inputs_list, init_outputs_list, indices, examples_for_plot, per_step_maes, per_step_debug

    def debug_plot_mae(self,per_step_maes,per_step_debug):
        max_mae_idx = int(np.argmax(per_step_maes))
        target = per_step_debug[max_mae_idx]
        print(
            f"[debug_drone] At max MAE idx {max_mae_idx} (t_rel {target['t_rel']}), rerunning and plotting via planner.plan")
        self.planner.debug_drone = True
        # Rerun planner at this index, to get the latest reliable dynamic output
        roll, pitch, yaw, thrust, x, y, z = self.planner.plan(
            target["initial_inputs"],
            target["initial_outputs"],
            target["reference_traj"]
        )

    def post_processing(self, pred, meas, input, outputs, indices):
        predicted_arr = np.stack(pred, axis=0)  # (num_examples, num_outputs, pred_h)
        measured_arr = np.stack(meas, axis=0)
        init_inputs_arr = np.stack(input, axis=0)
        init_outputs_arr = np.stack(outputs, axis=0)
        indices_arr = np.array(indices, dtype=int)

        # Save predictions
        predictions_file = os.path.join(self.output_folder, "predictions.npz")
        np.savez(
            predictions_file,
            indices=indices_arr,
            predicted_outputs=predicted_arr,
            measured_outputs=measured_arr,
            initial_inputs=init_inputs_arr,
            initial_outputs=init_outputs_arr,
        )