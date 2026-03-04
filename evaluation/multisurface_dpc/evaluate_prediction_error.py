'''
Test 1 — Self-prediction. Train on μ=0.3 predict on μ=0.3, same for 0.7 and 1.0. Three runs.
Test 2 — Cross-prediction. Train on μ=1.0, predict on μ=0.3 (and vice versa). Two runs, shows the extreme mismatch.
Test 3 — Mixed data, no sampling. Pool {0.3, 0.7, 1.0}, predict on each. Three runs.
Test 4 — Mixed data, with sampling. Same pool, same eval targets. Three runs.
'''
from copy import copy

import numpy as np
from matplotlib import pyplot as plt
from omegaconf import OmegaConf

from dataset.trajectory_dataset import TrajectoryDataset


class EvaluatePredictionError:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self):
        n_val = 100
        cfg_mu_03 = copy(self.cfg)
        cfg_mu_03.dataset.path = self.cfg.experiment.datasets.mu_03
        cfg_mu_06 = copy(self.cfg)
        cfg_mu_06.dataset.path = self.cfg.experiment.datasets.mu_06
        cfg_mu_07 = copy(self.cfg)
        cfg_mu_07.dataset.path = self.cfg.experiment.datasets.mu_07
        cfg_mu_08 = copy(self.cfg)
        cfg_mu_08.dataset.path = self.cfg.experiment.datasets.mu_08
        cfg_mu_10 = copy(self.cfg)
        cfg_mu_10.dataset.path = self.cfg.experiment.datasets.mu_10

        datasets = {"mu_03": TrajectoryDataset(cfg_mu_03),
                    #"mu_06": TrajectoryDataset(cfg_mu_06),
                    "mu_07": TrajectoryDataset(cfg_mu_07),
                    #"mu_08": TrajectoryDataset(cfg_mu_08),
                    "mu_10": TrajectoryDataset(cfg_mu_10),}
        validation_input_matrices = {}
        validation_output_matrices = {}

        for name, dataset in datasets.items():
            n_cols = dataset.input_matrix.shape[1]
            train_idx, val_idx = self.split_columns(n_cols, self.cfg.experiment.validation_split, self.cfg.experiment.seed)

            # Store validation set before overwriting
            validation_input_matrices[name] = dataset.input_matrix[:, val_idx]
            validation_output_matrices[name] = dataset.output_matrix[:, val_idx]

            # Shrink dataset to training columns only
            dataset.input_matrix = dataset.input_matrix[:, train_idx]
            dataset.output_matrix = dataset.output_matrix[:, train_idx]

        results = {}
        for name, dataset in datasets.items():
            #n_val = validation_input_matrices[name].shape[1]
            t_ini_in = self.cfg.controller.initialization_horizon * self.cfg.controller.num_inputs
            t_ini_out = self.cfg.controller.initialization_horizon * self.cfg.controller.num_outputs
            errors = []
            for i in range(n_val):
                print(f"\r{name}: {i + 1}/{n_val}", end="", flush=True)
                pred = datasets[name].predict_future_outputs(
                    validation_input_matrices[name][:t_ini_in, i],
                    validation_output_matrices[name][:t_ini_out, i],
                    validation_input_matrices[name][t_ini_in:, i])
                errors.append(np.sqrt(np.mean((pred - validation_output_matrices[name][t_ini_out:, i]) ** 2)))
            print()
            results[name] = errors

        # Test 2: Cross-prediction (extreme mismatch)
        cross_pairs = [("mu_10", "mu_03"), ("mu_03", "mu_10")]
        results_cross = {}
        for train_name, eval_name in cross_pairs:
            label = f"train {train_name} → eval {eval_name}"
            errors = []
            for i in range(n_val):
                print(f"\r{label}: {i + 1}/{n_val}", end="", flush=True)
                pred = datasets[train_name].predict_future_outputs(
                    validation_input_matrices[eval_name][:t_ini_in, i],
                    validation_output_matrices[eval_name][:t_ini_out, i],
                    validation_input_matrices[eval_name][t_ini_in:, i])
                errors.append(np.sqrt(np.mean((pred - validation_output_matrices[eval_name][t_ini_out:, i]) ** 2)))
            print()
            results_cross[label] = errors

        # Test 3: Mixed data, no sampling
        pooled_in = np.hstack([datasets[name].input_matrix for name in datasets])
        pooled_out = np.hstack([datasets[name].output_matrix for name in datasets])

        # Create a dataset shell with pooled matrices
        pooled_dataset = copy(datasets["mu_03"])
        pooled_dataset.input_matrix = pooled_in
        pooled_dataset.output_matrix = pooled_out

        results_mixed = {}
        for eval_name in datasets:
            label = f"eval {eval_name}"
            errors = []
            for i in range(n_val):
                print(f"\rTest 3 {label}: {i + 1}/{n_val}", end="", flush=True)
                pred = pooled_dataset.predict_future_outputs(
                    validation_input_matrices[eval_name][:t_ini_in, i],
                    validation_output_matrices[eval_name][:t_ini_out, i],
                    validation_input_matrices[eval_name][t_ini_in:, i])
                errors.append(np.sqrt(np.mean((pred - validation_output_matrices[eval_name][t_ini_out:, i]) ** 2)))
            print()
            results_mixed[label] = errors

        # Test 4: Mixed data, with contextual sampling
        pooled_dataset_sampled = copy(pooled_dataset)
        pooled_dataset_sampled.cfg = copy(self.cfg)
        OmegaConf.update(pooled_dataset_sampled.cfg, "controller.path_sampling.online_sampling", True)
        OmegaConf.update(pooled_dataset_sampled.cfg, "controller.path_sampling.sampling", "contextual")

        results_sampled = {}
        for eval_name in datasets:
            label = f"eval {eval_name}"
            errors = []
            for i in range(n_val):
                print(f"\rTest 4 {label}: {i + 1}/{n_val}", end="", flush=True)
                pred = pooled_dataset_sampled.predict_future_outputs(
                    validation_input_matrices[eval_name][:t_ini_in, i],
                    validation_output_matrices[eval_name][:t_ini_out, i],
                    validation_input_matrices[eval_name][t_ini_in:, i])
                errors.append(np.sqrt(np.mean((pred - validation_output_matrices[eval_name][t_ini_out:, i]) ** 2)))
            print()
            results_sampled[label] = errors

        # Reset config to avoid side effects
        OmegaConf.update(self.cfg, "controller.path_sampling.online_sampling", False)

        fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(22, 5))

        ax1.boxplot(results.values(), labels=results.keys())
        ax1.set_ylabel("RMSE")
        ax1.set_title("Test 1: Self-prediction")

        ax2.boxplot(results_cross.values(), labels=results_cross.keys())
        ax2.set_ylabel("RMSE")
        ax2.set_title("Test 2: Cross-prediction")
        ax2.tick_params(axis='x', rotation=15)

        ax3.boxplot(results_mixed.values(), labels=results_mixed.keys())
        ax3.set_ylabel("RMSE")
        ax3.set_title("Test 3: Mixed (no sampling)")

        ax4.boxplot(results_sampled.values(), labels=results_sampled.keys())
        ax4.set_ylabel("RMSE")
        ax4.set_title("Test 4: Mixed (contextual sampling)")

        y_max = max(ax.get_ylim()[1] for ax in (ax1, ax2, ax3, ax4))
        for ax in (ax1, ax2, ax3, ax4):
            ax.set_ylim(0, y_max)

        fig.tight_layout()
        fig.savefig("prediction_error_tests.png", dpi=150)
        plt.show()



    def split_columns(
            self,
            n_cols: int,
            val_ratio: float,
            seed: int,
    ):
        """Return (train_indices, val_indices) for a column-wise split."""
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_cols)
        n_val = max(1, int(round(n_cols * val_ratio)))
        return indices[n_val:], indices[:n_val]