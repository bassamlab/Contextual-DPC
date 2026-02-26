import numpy as np
import cvxpy

from controller.base.mpc import MPC

class LinearMPC(MPC):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _init_variables(self):
        ctrl = self.cfg.controller

        self.state_matrix = cvxpy.Variable((ctrl.num_states, ctrl.num_states))

        self.state_matrix_block = cvxpy.Parameter((ctrl.num_states*ctrl.prediction_horizon, ctrl.num_states*ctrl.prediction_horizon))
        self.state_matrix_block.value = np.zeros((ctrl.num_states*ctrl.prediction_horizon, ctrl.num_states*ctrl.prediction_horizon))
        self.input_matrix_block = cvxpy.Parameter((ctrl.num_states*ctrl.prediction_horizon, ctrl.num_inputs*ctrl.prediction_horizon))
        self.input_matrix_block.value = np.zeros((ctrl.num_states*ctrl.prediction_horizon, ctrl.num_inputs*ctrl.prediction_horizon))
        self.affine_term_block = cvxpy.Parameter(ctrl.num_states*ctrl.prediction_horizon)

        self.output_matrix_block = cvxpy.Parameter((ctrl.num_outputs*ctrl.prediction_horizon, ctrl.num_outputs*ctrl.prediction_horizon))
        self.output_matrix_block.value = np.zeros((ctrl.num_outputs*ctrl.prediction_horizon, ctrl.num_outputs*ctrl.prediction_horizon))
        self.feedthrough_matrix_block = cvxpy.Parameter((ctrl.num_outputs*ctrl.prediction_horizon, ctrl.num_inputs*ctrl.prediction_horizon))
        self.feedthrough_matrix_block.value = np.zeros((ctrl.num_outputs*ctrl.prediction_horizon, ctrl.num_inputs*ctrl.prediction_horizon))



    def _build_model(self, constraints):
        constraints = super()._build_model(constraints)

        # affine state space model
        constraints += [
            cvxpy.vec(self.future_states[:, 1:])
            == self.state_matrix_block @ cvxpy.vec(self.future_states[:, :-1])
            + self.input_matrix_block @ cvxpy.vec(self.future_inputs)
            + (self.affine_term_block)
        ]
        constraints += [self.future_outputs
                        == self.output_matrix_block @ cvxpy.vec(self.future_states[:,1:])
                        + self.feedthrough_matrix_block @ cvxpy.vec(self.future_inputs)
        ]

        # intial condition
        constraints += [self.future_states[:, 0] == self.initial_state]