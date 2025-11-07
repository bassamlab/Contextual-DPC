import os
import numpy as np
from experiments.base_experiment import BaseDroneExperiment
from controllers.DataProcessing.matrix_ops import (
    make_input_output_matrices,
    make_control_affine_input_output_matrices,
)
from controllers.drone.drone_dpc import DroneDPC

class DeePCprediction(BaseDroneExperiment):
    name = 'DPC_path_prediction'

    def __init__(self, cfg, preloaded_data=None):
        super().__init__(cfg, preloaded_data)
        self.ctrl = self.cfg.controller

    def run(self):
        # --- 1. Logging and training data ---
        self.setup_logger()
        self.setup_data_and_planner()

        # --- 2. Planner setup (with training data) ---
        self.planner = DroneDPC(self.data, self.cfg, logger=self.log, data_logger=self.data_logger)
        self.save_training_matrices()

        # --- 3. Load raw test data (from different dataset) ---
        self.test_raw = self.load_raw_test_data()

        # --- 4. Setup test matrices for prediction (uses only test_raw!) ---
        self.setup_test_matrices()

        # --- 5. Prediction loop ---
        self.data_logger.add_tracked_stats(['[PRED_EXP] metrics'])
        pred, meas, input, outputs, indices, examples_for_plot, per_step_maes, per_step_debug = self.main_loop()
        if getattr(self.cfg.controller, "debug_plot_mae", False):
            self.debug_plot_mae(per_step_maes, per_step_debug)
        self.post_processing(pred, meas, input, outputs, indices)
        self.data_logger.save_stats()

    def save_training_matrices(self):
        if self.verbose:
            print("[INFO] Saving training matrices to disk... ")
        td = self.data
        np.save(os.path.join(self.output_folder, "training_input_matrix.npy"), td["input_matrix"])
        np.save(os.path.join(self.output_folder, "training_output_matrix.npy"), td["output_matrix"])
        if getattr(self.cfg.controller, "normalization", False) and "normalization_stats" in td:
            np.savez(
                os.path.join(self.output_folder, "normalization_stats.npz"),
                **td["normalization_stats"]
            )

    def load_raw_test_data(self):
        """
        Loads *raw* test data (not preprocessed) for closed loop prediction using test_data config key.
        """
        test_data_name = self.cfg.experiments.get("test_data", None)
        if test_data_name is None:
            raise ValueError("No test_data specified in config")
        test_raw = self.find_compatible_raw_data(test_data_name)
        test_raw = test_raw[:,2:] #slicing of first two columns
        if self.verbose:
            print(f"[DeePCprediction] Loaded raw test data from '{test_data_name}', shape: {test_raw.shape}")
        # Compatibility check
        self._check_raw_test_data_compatible(test_raw)
        return test_raw

    def _check_raw_test_data_compatible(self, raw_data):
        expected_dim = self.cfg.controller.num_inputs + self.cfg.controller.num_outputs
        if raw_data.shape[1] != expected_dim:
            raise ValueError(
                f"Raw test data shape {raw_data.shape} not compatible with expected inputs+outputs ({expected_dim})"
            )

    def setup_test_matrices(self):
        """Setup sliding windows on raw test data for prediction."""
        ctrl = self.cfg.controller
        init_h = int(ctrl.initialization_horizon)
        pred_h = int(ctrl.prediction_horizon)
        num_inputs = int(ctrl.num_inputs)
        if ctrl.control_affine:
            self.test_input_matrix, self.test_output_matrix = (
                make_control_affine_input_output_matrices(self.test_raw, init_h, pred_h, num_inputs)
            )
        else:
            self.test_input_matrix, self.test_output_matrix = (
                make_input_output_matrices(self.test_raw, init_h, pred_h, num_inputs)
            )

    def main_loop(self):
        """Performs sliding-window predictions on the test set."""
        ctrl = self.ctrl
        init_h = int(ctrl.initialization_horizon)
        pred_h = int(ctrl.prediction_horizon)
        num_inputs = int(ctrl.num_inputs)
        num_outputs = int(ctrl.num_outputs)
        test_start_row = ctrl.initialization_horizon
        test_end_row = self.test_raw.shape[0] - ctrl.prediction_horizon
        # todo add bounding to experiment from configuration using max_test_points
        # todo add step size in data
        predicted_list, measured_list = [], []
        init_inputs_list, init_outputs_list, indices = [], [], []
        examples_for_plot, per_step_maes, per_step_debug = [], [], []


        for t_rel in range(test_start_row, test_end_row, self.cfg.experiments.sample_step):
            init_window = self.test_raw[t_rel - init_h : t_rel, :]
            future_window = self.test_raw[t_rel : t_rel + pred_h, :]
            initial_inputs = init_window[:, :num_inputs].T.copy()
            initial_outputs_raw = init_window[:, num_inputs : num_inputs + num_outputs].T.copy()

            if ctrl.control_affine:
                if initial_inputs.shape[1] != initial_outputs_raw.shape[1]:
                    raise RuntimeError("Init horizon mismatch")
                initial_outputs = np.vstack([initial_outputs_raw, initial_inputs])
            else:
                initial_outputs = initial_outputs_raw

            reference_traj = future_window[:, num_inputs : num_inputs + num_outputs].T.copy()
            #TODO validate if the comparison to tracking to this reference trajectory is valid
            #  - The system now asks how well wil you track a PID controller -> depending on how well the PID tracks is valid
            #  - But it is not truly predicting the output, but rather comparing to PID
            #making prediction
            #try:
            roll, pitch, yaw, thrust, x_pred, y_pred, z_pred = self.planner.plan(
                initial_inputs=initial_inputs,
                initial_outputs=initial_outputs,
                reference_trajectory=reference_traj,
            )
            #except Exception as e:
            #    print(f"planner.plan() failed at {t_rel} with exception: {e}")
            #    continue

            # Postprocessing results
            preds = np.vstack([x_pred, y_pred, z_pred])[:num_outputs, :]
            trues = future_window[:, num_inputs:num_inputs + num_outputs].T.copy()
            global_start = t_rel - init_h  # (no train/test split offset)

            # Saving appending results
            predicted_list.append(preds)
            measured_list.append(trues)
            init_inputs_list.append(initial_inputs)
            init_outputs_list.append(initial_outputs)
            indices.append(global_start)

            # Saving data to logger
            err = preds - trues
            mae_per_axis = np.mean(np.abs(err), axis=1)
            metrics = {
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


    def find_compatible_raw_data(self, train_data=None):
        """
        Finds raw data (.npy) compatible with current experiment settings,
        specifically for test-time prediction. Used only for loading
        'raw' data (not preprocessed into Hankel blocks etc).

        Returns: np.ndarray (raw data matrix)
        """
        from pathlib import Path
        import numpy as np
        import yaml

        data_dir = Path(self.cfg.experiments.data_dir)
        compatible_names = self.find_compatible_datasets()
        if not compatible_names:
            raise FileNotFoundError(f"No compatible datasets found in {data_dir}")

        # Candidate selection is as before
        if train_data:
            if train_data not in compatible_names:
                raise ValueError(f"Requested data_run '{train_data}' not in compatible datasets: {compatible_names}")
            candidate_dirs = [data_dir / train_data]
        else:
            candidate_dirs = [data_dir / name for name in compatible_names]

        for run_folder in candidate_dirs:
            # Find all matching raw input npy files
            npy_files = sorted(run_folder.glob("inputs_outputs*.npy"))
            for cfile in npy_files:
                cfg_file = cfile.parent / "run_config.yaml"
                if not cfg_file.exists():
                    continue
                with open(cfg_file) as f:
                    rcfg = yaml.safe_load(f)
                # Compare frequency etc for compatibility
                if (
                        rcfg.get('experiments', {}).get('simulation_freq_hz') == self.cfg.experiments.simulation_freq_hz and
                        rcfg.get('experiments', {}).get('control_freq_hz') == self.cfg.experiments.control_freq_hz
                ):
                    data = np.load(cfile)
                    return data  # Return first compatible

        raise FileNotFoundError(f"No compatible raw data found in {data_dir}")