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

    def __init__(self, cfg, preloaded_data):
        super().__init__(cfg, preloaded_data)
        self.ctrl = self.cfg.controller
        self.test_input_matrix = []
        self.test_output_matrix = []


    def run(self):
        self.setup_logger()
        self.setup_data_and_planner()
        self.split_data()
        self.planner = DroneDPC(self.train_raw, self.cfg, logger=self.log, data_logger=self.data_logger)
        self.save_training_matrices()
        self.setup_test_matrices()
        self.data_logger.add_tracked_stats(['[PRED_EXP] metrics'])
        pred, meas, input, outputs, indices, examples_for_plot = self.main_loop()
        self.post_processing(pred, meas, input, outputs, indices)
        self.data_logger.save_stats() # only save custom logging and not

    def split_data(self):
        """splits data into training and test data """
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

        for t_rel in range(test_start_row, test_end_row, self.cfg.experiments.sample_step):
            init_window = self.test_raw[t_rel - init_h:t_rel, :]  # shape (init_h, features)
            future_window = self.test_raw[t_rel:t_rel + pred_h, :]  # shape (pred_h, features)

            # Build initial inputs & outputs (raw)
            initial_inputs = init_window[:, :num_inputs].T.copy()  # (num_inputs, init_h)
            initial_outputs_raw = init_window[:, num_inputs:num_inputs + num_outputs].T.copy()  # (num_outputs, init_h)

            # For control-affine planners, DroneDPC expects initial_outputs to include inputs
            # appended to outputs (output_dim = num_outputs + num_inputs). Stack them.
            if self.ctrl.control_affine:
                # Ensure shapes match: both have second axis init_h
                if initial_inputs.shape[1] != initial_outputs_raw.shape[1]:
                    raise RuntimeError("Initialization horizon mismatch between inputs and outputs")
                initial_outputs = np.vstack([initial_outputs_raw, initial_inputs])  # (num_outputs+num_inputs, init_h)
            else:
                initial_outputs = initial_outputs_raw  # (num_outputs, init_h)

            # reference trajectory: only state outputs are provided (num_outputs x pred_h)
            # DroneDPC.pad_reference_trajectory will pad rows to planner.output_dim if needed.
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

            predicted_list.append(preds)
            measured_list.append(trues)
            init_inputs_list.append(initial_inputs)
            init_outputs_list.append(initial_outputs)
            # map to original-data row index of prediction start
            indices.append(t_rel + (self.train_len - init_h))

        return predicted_list, measured_list, init_inputs_list, init_outputs_list, indices, examples_for_plot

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

        # Compute metrics
        err = predicted_arr - measured_arr  # shape (num_examples, num_outputs, pred_h)
        mse_per_axis = np.mean(err ** 2, axis=(0, 2))  # per-output averaged across examples and horizon
        rmse_per_axis = np.sqrt(mse_per_axis)
        mae_per_axis = np.mean(np.abs(err), axis=(0, 2))
        overall_rmse = np.sqrt(np.mean(err ** 2))
        overall_mae = np.mean(np.abs(err))


        metrics = {
            "rmse_per_axis": rmse_per_axis.tolist(),
            "mae_per_axis": mae_per_axis.tolist(),
            "overall_rmse": float(overall_rmse),
            "overall_mae": float(overall_mae),
            "num_examples": int(predicted_arr.shape[0]),
        }

        self.data_logger.stats_log({'[PRED_EXP] metrics':metrics})