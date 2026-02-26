import logging
from dataclasses import dataclass

import cvxpy
import numpy as np
import time

from controller.base.predictive_controller import PredictiveController  # adjust import path as needed

topic = 'mpc'

@dataclass
class MPCInitialCondition:
    initial_state: np.ndarray

class MPC(PredictiveController):
    def __init__(self, *args, **kwargs):
        self.log = logging.getLogger(topic)  # override logger name before super().__init__
        super().__init__(*args, **kwargs)

    def _init_variables(self):
        super()._init_variables()

        ctrl = self.config.controller

        self.initial_state = cvxpy.Parameter(ctrl.num_states)
        self.initial_state.value = np.zeros(ctrl.num_states)

        self.future_states = cvxpy.Parameter(ctrl.num_states, ctrl.prediction_horizon+1)
        self.future_states.value = np.zeros(ctrl.num_states, ctrl.prediction_horizon+1)

    def _update_variables(self, reference_trajectory, initial_condition):
        super()._update_variables(reference_trajectory, initial_condition)

        ctrl = self.config.controller

        self.initial_state.value = np.array(initial_condition.initial_state)