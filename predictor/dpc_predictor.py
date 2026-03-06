from copy import copy

import cvxpy
import numpy as np
from omegaconf import OmegaConf

from dataset.trajectory_dataset import TrajectoryDataset


class DPCPredictor:
    """Owns a TrajectoryDataset and the CVXPY prediction problem."""

    def __init__(self, dataset: TrajectoryDataset, cfg=None):
        self.dataset = dataset
        if cfg is not None:
            self.dataset.cfg = cfg

        self.cfg = self.dataset.cfg
        self.num_inputs = self.dataset.num_inputs
        self.num_outputs = self.dataset.num_outputs
        self.init_horizon = self.dataset.init_horizon
        self.prediction_horizon = self.dataset.prediction_horizon
        self.num_traj = self.cfg.controller.num_traj

        # CVXPY problem
        self._prob = None
        self.Up = None
        self.Yp = None
        self.Uf = None
        self.Yf = None
        self.uini = None
        self.yini = None
        self.ufut = None
        self.g = None
        self.s_up = None
        self.s_y = None

    @classmethod
    def from_cfg(cls, cfg):
        return cls(TrajectoryDataset(cfg), cfg)

    @classmethod
    def from_matrices(cls, source_dataset: TrajectoryDataset, input_matrix, output_matrix, cfg=None):
        ds = copy(source_dataset)
        ds.input_matrix = input_matrix
        ds.output_matrix = output_matrix
        if cfg is not None:
            ds.cfg = cfg
        return cls(ds)

    def _build_problem(self, past_inputs):
        if self.cfg.controller.path_sampling.online_sampling:
            num_traj = self.cfg.controller.num_traj
        else:
            num_traj = self.dataset.input_matrix.shape[1]
        self.Up = cvxpy.Parameter((self.init_horizon * self.num_inputs, num_traj))
        self.Yp = cvxpy.Parameter((self.init_horizon * self.num_outputs, num_traj))
        self.Uf = cvxpy.Parameter((self.prediction_horizon * self.num_inputs, num_traj))
        self.Yf = cvxpy.Parameter((self.prediction_horizon * self.num_outputs, num_traj))

        self.Up.value, self.Uf.value, self.Yp.value, self.Yf.value = (self.dataset.input_matrix[:self.init_horizon*self.num_inputs,:num_traj],
                                                                     self.dataset.input_matrix[self.init_horizon * self.num_inputs:, :num_traj],
                                                                     self.dataset.output_matrix[:self.init_horizon * self.num_outputs, :num_traj],
                                                                     self.dataset.output_matrix[self.init_horizon * self.num_outputs:, :num_traj],)

        self.uini = cvxpy.Parameter(past_inputs.shape)
        self.yini = cvxpy.Parameter(self.init_horizon * self.num_outputs)
        self.ufut = cvxpy.Parameter(self.prediction_horizon * self.num_inputs)

        self.g = cvxpy.Variable(num_traj)
        self.s_up = cvxpy.Variable(self.init_horizon * self.num_inputs)
        self.s_y = cvxpy.Variable(self.init_horizon * self.num_outputs)
        self.s_uf = cvxpy.Variable(self.prediction_horizon * self.num_inputs)

        constraints = [
            self.Up @ self.g == self.uini + self.s_up,
            self.Yp @ self.g == self.yini + self.s_y,
            self.Uf @ self.g == self.ufut + self.s_uf,
        ]

        lambda_g = self.cfg.controller.lambda_g
        lambda_su = self.cfg.controller.lambda_sigma
        lambda_sy = self.cfg.controller.lambda_sigma
        lambda_suf = self.cfg.controller.lambda_sigma

        objective = 0.0
        objective += lambda_g * cvxpy.quad_form(self.g, np.diag(np.ones(num_traj))) * num_traj
        #objective += lambda_g * cvxpy.norm1(self.g) * num_traj
        objective += num_traj * lambda_sy * cvxpy.quad_form(
            cvxpy.vec(self.s_y), np.diag(np.ones(self.num_outputs * self.init_horizon)))
        objective += num_traj * lambda_su * cvxpy.quad_form(
            cvxpy.vec(self.s_up), np.diag(np.ones(self.num_inputs * self.init_horizon)))
        objective += num_traj * lambda_suf * cvxpy.quad_form(
            cvxpy.vec(self.s_uf), np.diag(np.ones(self.num_inputs * self.prediction_horizon)))

        self._prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)

    def predict(self, past_inputs, past_outputs, future_inputs, future_outputs=None):
        if self._prob is None:
            self._build_problem(past_inputs)

        # Trajectory selection (if enabled)
        if self.cfg.controller.path_sampling.online_sampling:
            [
                self.Up.value, self.Uf.value,
                self.Yp.value, self.Yf.value,
                meta
            ] = self.dataset.select_trajectories(
                self.cfg,
                initial_inputs=np.matrix.flatten(past_inputs, order="F"),
                initial_outputs=np.matrix.flatten(past_outputs, order="F"),
                reference_inputs=np.matrix.flatten(future_inputs, order="F"),
                #reference_future=np.matrix.flatten(future_outputs, order="F"),
            )

        self.uini.value = past_inputs
        self.yini.value = past_outputs
        self.ufut.value = future_inputs

        self._prob.solve(solver=cvxpy.OSQP)

        return (self.Yf @ self.g).value

    def reset_problem(self):
        self._prob = None

    def enable_sampling(self, method="contextual"):
        self.reset_problem()
        OmegaConf.update(self.cfg, "controller.path_sampling.online_sampling", True)
        OmegaConf.update(self.cfg, "controller.path_sampling.sampling", method)

    def disable_sampling(self):
        self.reset_problem()
        OmegaConf.update(self.cfg, "controller.path_sampling.online_sampling", False)